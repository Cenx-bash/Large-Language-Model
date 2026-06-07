package io.github.jllm.core.memory;

import java.lang.ref.Cleaner;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Thread-safe slab-based off-heap memory pool.
 *
 * <h2>Design rationale</h2>
 * Tensor operations allocate and free intermediate buffers at high frequency.
 * JVM {@code byte[]} arrays would put enormous pressure on the GC — every
 * large array counts as a long-lived object and fragments the heap.
 * Off-heap {@link ByteBuffer#allocateDirect} avoids GC entirely but incurs a
 * costly {@code mmap}/{@code malloc} system call on every allocation.
 *
 * <p>This pool maintains per-thread free-lists of pre-allocated slabs bucketed
 * by power-of-two size classes (64 bytes … 2 GiB). Allocation is O(1) when a
 * slab of the right size is available; eviction returns memory to the OS when
 * the pool grows past a configurable high-water mark.
 *
 * <h2>Thread safety</h2>
 * {@link PooledBuffer} instances are <em>not</em> thread-safe — they are
 * intended to be used by a single thread (or an explicit lock at call sites).
 * The pool itself is thread-safe for concurrent allocation and release.
 *
 * <h2>Memory lifecycle</h2>
 * Callers <em>must</em> call {@link PooledBuffer#release()} when done. To
 * guard against leaks a {@link Cleaner} registration is made; if the GC
 * collects an unreleased buffer it is returned to the pool automatically,
 * although late returns waste VRAM/RAM until then.
 */
public final class MemoryPool {

    private static final int  MIN_SIZE_CLASS  = 6;   // 2^6  =  64 bytes
    private static final int  MAX_SIZE_CLASS  = 31;  // 2^31 =   2 GiB
    private static final int  SIZE_CLASSES    = MAX_SIZE_CLASS - MIN_SIZE_CLASS + 1;
    private static final long DEFAULT_MAX_BYTES = 4L * 1024 * 1024 * 1024; // 4 GiB

    private static final Cleaner CLEANER = Cleaner.create();

    /** Global singleton — most callers should use this. */
    public static final MemoryPool GLOBAL = new MemoryPool(DEFAULT_MAX_BYTES);

    // One free-list per size class.  ConcurrentHashMap<sizeClass → Deque<ByteBuffer>>
    private final ConcurrentHashMap<Integer, Deque<ByteBuffer>> freeLists =
            new ConcurrentHashMap<>(SIZE_CLASSES);

    private final long maxPoolBytes;
    private final AtomicLong pooledBytes  = new AtomicLong(0);
    private final AtomicLong totalAlloc   = new AtomicLong(0);
    private final AtomicLong totalReused  = new AtomicLong(0);

    public MemoryPool(long maxPoolBytes) {
        this.maxPoolBytes = maxPoolBytes;
    }

    // -------------------------------------------------------------------------
    // Public API
    // -------------------------------------------------------------------------

    /**
     * Allocates a direct {@link ByteBuffer} of at least {@code bytes} bytes.
     * The buffer's byte order is set to {@link ByteOrder#LITTLE_ENDIAN} to
     * match native layouts on x86/ARM; callers that need big-endian must
     * set it explicitly after acquisition.
     *
     * @param bytes requested minimum capacity
     * @return a {@link PooledBuffer} wrapping the allocation
     */
    public PooledBuffer acquire(long bytes) {
        if (bytes <= 0) throw new IllegalArgumentException("bytes must be positive, got " + bytes);
        if (bytes > Integer.MAX_VALUE) throw new IllegalArgumentException("Cannot allocate > 2 GiB in a single buffer");

        int sizeClass = sizeClassFor((int) bytes);
        int slabSize  = 1 << sizeClass;

        // Try the free list first
        Deque<ByteBuffer> freeList = freeLists.computeIfAbsent(sizeClass, k -> new ArrayDeque<>());
        ByteBuffer buf;
        synchronized (freeList) {
            buf = freeList.pollFirst();
        }

        if (buf != null) {
            pooledBytes.addAndGet(-slabSize);
            totalReused.incrementAndGet();
            buf.clear();
            buf.order(ByteOrder.LITTLE_ENDIAN);
            return wrap(buf, sizeClass);
        }

        // Allocate fresh
        totalAlloc.incrementAndGet();
        buf = ByteBuffer.allocateDirect(slabSize).order(ByteOrder.LITTLE_ENDIAN);
        return wrap(buf, sizeClass);
    }

    /** Convenience overload accepting {@code int} bytes. */
    public PooledBuffer acquire(int bytes) { return acquire((long) bytes); }

    /**
     * Returns a buffer to the pool. Called internally by {@link PooledBuffer#release()}.
     * If the pool is full, the buffer is discarded (native memory freed by GC/Cleaner).
     */
    void release(ByteBuffer buf, int sizeClass) {
        int slabSize = 1 << sizeClass;
        long current = pooledBytes.get();
        if (current + slabSize > maxPoolBytes) {
            // Let native memory be freed — the ByteBuffer has no Java referents
            return;
        }
        Deque<ByteBuffer> freeList = freeLists.computeIfAbsent(sizeClass, k -> new ArrayDeque<>());
        synchronized (freeList) {
            freeList.addFirst(buf);
        }
        pooledBytes.addAndGet(slabSize);
    }

    // -------------------------------------------------------------------------
    // Stats
    // -------------------------------------------------------------------------

    /** Bytes currently sitting in the pool waiting for reuse. */
    public long pooledBytes()  { return pooledBytes.get(); }
    /** Total number of native allocations performed (cache misses). */
    public long totalAlloc()   { return totalAlloc.get(); }
    /** Total number of successful pool hits (cache hits). */
    public long totalReused()  { return totalReused.get(); }
    /** Pool hit rate as a fraction 0–1. */
    public double hitRate() {
        long total = totalAlloc.get() + totalReused.get();
        return total == 0 ? 0.0 : (double) totalReused.get() / total;
    }

    // -------------------------------------------------------------------------
    // Internals
    // -------------------------------------------------------------------------

    /** Returns the smallest power-of-two size class ≥ {@code bytes}. */
    private static int sizeClassFor(int bytes) {
        int cls = Math.max(MIN_SIZE_CLASS, 32 - Integer.numberOfLeadingZeros(bytes - 1));
        if (cls > MAX_SIZE_CLASS) throw new OutOfMemoryError("Requested allocation too large: " + bytes);
        return cls;
    }

    private PooledBuffer wrap(ByteBuffer buf, int sizeClass) {
        PooledBuffer pb = new PooledBuffer(buf, sizeClass, this);
        CLEANER.register(pb, new ReleasAction(buf, sizeClass, this));
        return pb;
    }

    // Cleaner action — must not hold a reference to PooledBuffer itself.
    private record ReleasAction(ByteBuffer buf, int sizeClass, MemoryPool pool)
            implements Runnable {
        @Override
        public void run() { pool.release(buf, sizeClass); }
    }

    // -------------------------------------------------------------------------
    // PooledBuffer — a handle to a pooled off-heap allocation
    // -------------------------------------------------------------------------

    /**
     * A lightweight handle wrapping a pooled direct {@link ByteBuffer}.
     *
     * <p>Obtain via {@link MemoryPool#acquire(long)}.
     * Must be released via {@link #release()} when no longer needed.
     * Using a buffer after release is undefined behaviour.
     */
    public static final class PooledBuffer implements AutoCloseable {

        private volatile ByteBuffer buffer;
        private final int sizeClass;
        private final MemoryPool pool;

        PooledBuffer(ByteBuffer buffer, int sizeClass, MemoryPool pool) {
            this.buffer    = buffer;
            this.sizeClass = sizeClass;
            this.pool      = pool;
        }

        /** The underlying {@link ByteBuffer}. Position is always 0 after acquisition. */
        public ByteBuffer buffer() {
            ByteBuffer b = buffer;
            if (b == null) throw new IllegalStateException("PooledBuffer already released");
            return b;
        }

        /** Capacity in bytes of the underlying slab (always a power of two). */
        public int capacity() { return 1 << sizeClass; }

        /**
         * Returns this buffer to the pool.
         * Idempotent — safe to call multiple times; subsequent calls are no-ops.
         */
        public void release() {
            ByteBuffer b = buffer;
            if (b != null) {
                buffer = null;
                pool.release(b, sizeClass);
            }
        }

        /** Implements {@link AutoCloseable} for try-with-resources usage. */
        @Override
        public void close() { release(); }
    }
}