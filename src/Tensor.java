package io.github.jllm.core.tensor;

import io.github.jllm.core.dtype.DType;
import io.github.jllm.core.dtype.HalfPrecision;
import io.github.jllm.core.memory.MemoryPool;
import io.github.jllm.core.memory.MemoryPool.PooledBuffer;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Core N-dimensional tensor backed by off-heap direct memory.
 *
 * <h2>Memory model</h2>
 * Data lives in a {@link PooledBuffer} obtained from a {@link MemoryPool}.
 * Tensor views ({@link #view}, {@link #transpose}, {@link #unsqueeze}) share the
 * same buffer with a different {@link TensorShape}; they do <em>not</em> own the
 * buffer and will not release it.
 *
 * <h2>Autograd integration</h2>
 * When {@code requiresGrad == true}, a gradient tensor and a backward function
 * are stored here. The computation graph is built lazily via
 * {@link #setGradFn(GradFn)}. This mimics PyTorch's leaf/non-leaf distinction.
 *
 * <h2>Thread safety</h2>
 * Tensors are <em>not</em> thread-safe. Concurrent mutation from multiple threads
 * requires external synchronisation. Read-only access (element reads, shape
 * queries) is safe from multiple threads only when no concurrent write is in
 * progress.
 *
 * <h2>Naming</h2>
 * An optional {@link #name} is carried for debugging and profiling. It is never
 * used in equality or hashing.
 */
public final class Tensor implements AutoCloseable {

    // -------------------------------------------------------------------------
    // Fields
    // -------------------------------------------------------------------------

    private final TensorShape shape;
    private final DType       dtype;

    /** Backing storage. Null for view tensors that don't own memory. */
    private final PooledBuffer ownedBuffer;

    /** Direct byte buffer — always non-null, points into ownedBuffer or a shared slab. */
    private final ByteBuffer data;

    /** Optional debug name. */
    private final String name;

    // --- Autograd ---
    private volatile boolean requiresGrad;
    private volatile Tensor  grad;
    private final    AtomicReference<GradFn> gradFn = new AtomicReference<>();

    /** Whether this tensor is a leaf (created by the user, not an op output). */
    private final boolean isLeaf;

    // -------------------------------------------------------------------------
    // Factories
    // -------------------------------------------------------------------------

    /**
     * Allocates a new zero-initialised FP32 tensor from the global pool.
     * This is the most common entry point.
     */
    public static Tensor zeros(int... dims) {
        return zeros(TensorShape.of(dims), DType.FLOAT32, MemoryPool.GLOBAL);
    }

    public static Tensor zeros(TensorShape shape, DType dtype, MemoryPool pool) {
        long bytes = dtype.bufferBytes(shape.numElements());
        PooledBuffer pb = pool.acquire(bytes);
        // Direct buffers from the pool may contain stale data — zero fill.
        zeroFill(pb.buffer(), (int) bytes);
        return new Tensor(shape, dtype, pb, pb.buffer(), null, false, true);
    }

    /**
     * Creates a tensor from an existing FP32 float array (copies the data).
     */
    public static Tensor fromArray(float[] data, int... dims) {
        TensorShape shape = TensorShape.of(dims);
        if (data.length != shape.numElements())
            throw new IllegalArgumentException(
                "Array length " + data.length + " != product of dims " + Arrays.toString(dims));
        PooledBuffer pb = MemoryPool.GLOBAL.acquire((long) data.length * 4);
        FloatBuffer  fb = pb.buffer().asFloatBuffer();
        fb.put(data);
        return new Tensor(shape, DType.FLOAT32, pb, pb.buffer(), null, false, true);
    }

    /**
     * Creates a non-owning view over a raw {@link ByteBuffer} with a given shape.
     * Used internally by persistence loaders.
     */
    public static Tensor wrap(ByteBuffer buf, TensorShape shape, DType dtype) {
        return new Tensor(shape, dtype, null, buf.slice(), null, false, false);
    }

    /** Creates a scalar tensor. */
    public static Tensor scalar(float value) {
        Tensor t = zeros(TensorShape.scalar(), DType.FLOAT32, MemoryPool.GLOBAL);
        t.data.asFloatBuffer().put(0, value);
        return t;
    }

    // -------------------------------------------------------------------------
    // Private constructor
    // -------------------------------------------------------------------------

    private Tensor(TensorShape shape, DType dtype, PooledBuffer ownedBuffer,
                   ByteBuffer data, String name, boolean requiresGrad, boolean isLeaf) {
        this.shape        = shape;
        this.dtype        = dtype;
        this.ownedBuffer  = ownedBuffer;
        this.data         = data;
        this.name         = name;
        this.requiresGrad = requiresGrad;
        this.isLeaf       = isLeaf;
    }

    // -------------------------------------------------------------------------
    // Shape / dtype accessors
    // -------------------------------------------------------------------------

    public TensorShape shape()      { return shape; }
    public DType       dtype()      { return dtype; }
    public int         ndim()       { return shape.ndim(); }
    public int         dim(int a)   { return shape.dim(a); }
    public long        numElements(){ return shape.numElements(); }
    public String      name()       { return name; }

    // -------------------------------------------------------------------------
    // Data accessors (FP32 view)
    // -------------------------------------------------------------------------

    /**
     * Returns the element at the given multi-dimensional index as a float.
     * Automatically dequantizes FP16/BF16/INT8 values.
     */
    public float getFloat(int... indices) {
        long offset = shape.linearIndex(indices);
        return getFloatAtLinear(offset);
    }

    /** Returns the element at linear (flattened) offset {@code idx}. */
    public float getFloatAtLinear(long idx) {
        return switch (dtype) {
            case FLOAT32 -> data.getFloat((int) (idx * 4));
            case FLOAT16 -> HalfPrecision.fp16ToFloat(data.getShort((int) (idx * 2)));
            case BFLOAT16 -> HalfPrecision.bf16ToFloat(data.getShort((int) (idx * 2)));
            case INT8 -> data.get((int) idx) / 127.0f;
            case INT32 -> (float) data.getInt((int) (idx * 4));
            case INT64 -> (float) data.getLong((int) (idx * 8));
            default -> throw new UnsupportedOperationException("getFloat not supported for " + dtype);
        };
    }

    /**
     * Sets the element at the given multi-dimensional index.
     * Value is automatically quantized to this tensor's dtype.
     */
    public void setFloat(float value, int... indices) {
        long offset = shape.linearIndex(indices);
        setFloatAtLinear(value, offset);
    }

    public void setFloatAtLinear(float value, long idx) {
        switch (dtype) {
            case FLOAT32  -> data.putFloat((int) (idx * 4), value);
            case FLOAT16  -> data.putShort((int) (idx * 2), HalfPrecision.floatToFp16(value));
            case BFLOAT16 -> data.putShort((int) (idx * 2), HalfPrecision.floatToBf16(value));
            case INT8     -> data.put((int) idx, (byte) Math.round(value * 127));
            case INT32    -> data.putInt((int) (idx * 4), (int) value);
            case INT64    -> data.putLong((int) (idx * 8), (long) value);
            default       -> throw new UnsupportedOperationException("setFloat not supported for " + dtype);
        }
    }

    /**
     * Copies all element values into a new float array.
     * Requires this tensor to be contiguous.
     */
    public float[] toFloatArray() {
        if (!shape.isContiguous())
            throw new IllegalStateException("toFloatArray() requires contiguous tensor; call contiguous() first");
        long n = numElements();
        if (n > Integer.MAX_VALUE) throw new ArithmeticException("Tensor too large for float array");
        float[] out = new float[(int) n];
        if (dtype == DType.FLOAT32) {
            data.asFloatBuffer().get(out);
        } else {
            for (int i = 0; i < out.length; i++) {
                out[i] = getFloatAtLinear(i);
            }
        }
        return out;
    }

    /** Provides direct access to the underlying ByteBuffer. Use with care. */
    public ByteBuffer rawBuffer() { return data; }

    // -------------------------------------------------------------------------
    // Views and reshaping (zero-copy)
    // -------------------------------------------------------------------------

    /**
     * Returns a view with a new shape. Does not copy data.
     * The original tensor must be contiguous.
     */
    public Tensor view(int... newDims) {
        TensorShape newShape = shape.reshape(newDims);
        return new Tensor(newShape, dtype, null, data, name, requiresGrad, false);
    }

    /** Returns a view with dimensions {@code axis0} and {@code axis1} swapped. */
    public Tensor transpose(int axis0, int axis1) {
        TensorShape newShape = shape.transpose(axis0, axis1);
        return new Tensor(newShape, dtype, null, data, name, requiresGrad, false);
    }

    /** Inserts a size-1 dimension at {@code axis}. */
    public Tensor unsqueeze(int axis) {
        return new Tensor(shape.unsqueeze(axis), dtype, null, data, name, requiresGrad, false);
    }

    /** Removes all size-1 dimensions. */
    public Tensor squeeze() {
        return new Tensor(shape.squeeze(), dtype, null, data, name, requiresGrad, false);
    }

    /**
     * Returns a contiguous copy with row-major strides.
     * If already contiguous, returns {@code this}.
     */
    public Tensor contiguous() {
        if (shape.isContiguous()) return this;
        // Materialise a fresh copy
        Tensor out = Tensor.zeros(shape.dims(), dtype, MemoryPool.GLOBAL);
        long n = numElements();
        for (long i = 0; i < n; i++) {
            out.setFloatAtLinear(getFloatAtLinear(i), i);
        }
        return out;
    }

    /**
     * Returns a new tensor cast to {@code targetDtype}.
     * If already the target dtype, returns {@code this}.
     */
    public Tensor castTo(DType targetDtype) {
        if (this.dtype == targetDtype) return this;
        Tensor out = Tensor.zeros(shape, targetDtype, MemoryPool.GLOBAL);
        long n = numElements();
        for (long i = 0; i < n; i++) {
            out.setFloatAtLinear(getFloatAtLinear(i), i);
        }
        return out;
    }

    // -------------------------------------------------------------------------
    // Autograd
    // -------------------------------------------------------------------------

    public boolean requiresGrad() { return requiresGrad; }
    public boolean isLeaf()       { return isLeaf; }

    public Tensor requiresGrad(boolean require) {
        if (!isLeaf && require)
            throw new IllegalStateException("requiresGrad can only be changed on leaf tensors");
        this.requiresGrad = require;
        return this;
    }

    /** Returns the accumulated gradient tensor, or null if none has been computed. */
    public Tensor grad() { return grad; }

    /** Accumulates {@code g} into the gradient. Creates gradient tensor if needed. */
    public void accumulateGrad(Tensor g) {
        Objects.requireNonNull(g, "gradient must not be null");
        if (grad == null) {
            grad = Tensor.zeros(shape, DType.FLOAT32, MemoryPool.GLOBAL);
        }
        // In-place addition — grad += g
        long n = numElements();
        for (long i = 0; i < n; i++) {
            grad.setFloatAtLinear(grad.getFloatAtLinear(i) + g.getFloatAtLinear(i), i);
        }
    }

    /** Zeroes the gradient tensor if present. */
    public void zeroGrad() {
        if (grad != null) {
            zeroFill(grad.data, (int) dtype.bufferBytes(numElements()));
        }
    }

    public GradFn gradFn()             { return gradFn.get(); }
    public void   setGradFn(GradFn fn) { gradFn.set(fn); }

    // -------------------------------------------------------------------------
    // Naming
    // -------------------------------------------------------------------------

    public Tensor named(String name) {
        return new Tensor(shape, dtype, ownedBuffer, data, name, requiresGrad, isLeaf);
    }

    // -------------------------------------------------------------------------
    // Resource management
    // -------------------------------------------------------------------------

    /**
     * Releases the backing memory to the pool.
     * View tensors (non-owning) are silently ignored.
     * Gradient tensors are also released.
     */
    @Override
    public void close() {
        if (ownedBuffer != null) ownedBuffer.release();
        if (grad != null) grad.close();
    }

    // -------------------------------------------------------------------------
    // Object overrides
    // -------------------------------------------------------------------------

    @Override
    public String toString() {
        String n = (name != null) ? name + ":" : "";
        return "Tensor[" + n + dtype + shape + ", requiresGrad=" + requiresGrad + "]";
    }

    // -------------------------------------------------------------------------
    // Internal utilities
    // -------------------------------------------------------------------------

    private static void zeroFill(ByteBuffer buf, int bytes) {
        buf.clear();
        // Use putLong for speed on 8-byte chunks
        int longs = bytes / 8;
        for (int i = 0; i < longs; i++) buf.putLong(0L);
        int rem = bytes % 8;
        for (int i = 0; i < rem; i++) buf.put((byte) 0);
        buf.clear();
    }

    // -------------------------------------------------------------------------
    // Functional interface for backward pass
    // -------------------------------------------------------------------------

    /**
     * A backward function stored in a non-leaf tensor.
     * Given the gradient of the loss w.r.t. this tensor's output,
     * it computes and accumulates gradients into the input tensors.
     */
    @FunctionalInterface
    public interface GradFn {
        /**
         * @param outputGrad gradient of loss w.r.t. the output of the operation
         */
        void backward(Tensor outputGrad);
    }
}