package io.github.jllm.core.tensor;

import java.util.Arrays;

/**
 * Immutable descriptor for the shape of an N-dimensional tensor.
 *
 * <h2>Design decisions</h2>
 * <ul>
 *   <li>Shapes are value types (immutable, compared by content). All mutation
 *       returns a new {@code TensorShape}.</li>
 *   <li>Stride information is computed eagerly in <em>row-major (C) order</em>,
 *       matching NumPy/PyTorch defaults. This enables fast linear-index
 *       computation without per-element stride lookups.</li>
 *   <li>Shape arithmetic (broadcast, reshape, slice, transpose) is validated
 *       at construction time so errors surface immediately, not during a kernel
 *       call deep in the call stack.</li>
 * </ul>
 *
 * <h2>Stride semantics</h2>
 * For a shape [d0, d1, d2], the strides are [d1*d2, d2, 1]. An element at
 * logical index (i, j, k) lives at linear offset {@code i*strides[0] + j*strides[1] + k}.
 * Non-contiguous views (transpose, slice) carry custom strides and a non-zero
 * {@link #offset()} into the backing storage.
 */
public final class TensorShape {

    private final int[]  dims;
    private final long[] strides;  // row-major strides
    private final long   offset;   // element offset into backing storage
    private final long   numElements;

    // -------------------------------------------------------------------------
    // Factories
    // -------------------------------------------------------------------------

    /** Creates a contiguous shape with row-major strides from {@code dims}. */
    public static TensorShape of(int... dims) {
        validateDims(dims);
        long[] strides = computeContiguousStrides(dims);
        long   n       = computeNumElements(dims);
        return new TensorShape(dims.clone(), strides, 0L, n);
    }

    /** Creates a shape with explicit strides and offset (for views/slices). */
    public static TensorShape ofWithStrides(int[] dims, long[] strides, long offset) {
        if (dims.length != strides.length)
            throw new IllegalArgumentException("dims.length != strides.length");
        validateDims(dims);
        return new TensorShape(dims.clone(), strides.clone(), offset, computeNumElements(dims));
    }

    /** Scalar shape — zero dimensions, one element. */
    public static TensorShape scalar() {
        return new TensorShape(new int[0], new long[0], 0L, 1L);
    }

    // -------------------------------------------------------------------------
    // Constructor (private)
    // -------------------------------------------------------------------------

    private TensorShape(int[] dims, long[] strides, long offset, long numElements) {
        this.dims        = dims;
        this.strides     = strides;
        this.offset      = offset;
        this.numElements = numElements;
    }

    // -------------------------------------------------------------------------
    // Accessors
    // -------------------------------------------------------------------------

    /** Number of dimensions. */
    public int ndim() { return dims.length; }

    /** Size of dimension {@code axis} (supports negative indexing). */
    public int dim(int axis) {
        int a = normalizeAxis(axis);
        return dims[a];
    }

    /** All dimension sizes as a defensive copy. */
    public int[] dims() { return dims.clone(); }

    /** Stride of dimension {@code axis} in elements (not bytes). */
    public long stride(int axis) { return strides[normalizeAxis(axis)]; }

    /** All strides as a defensive copy. */
    public long[] strides() { return strides.clone(); }

    /** Element offset of this view into its backing storage. */
    public long offset() { return offset; }

    /** Total number of logical elements. */
    public long numElements() { return numElements; }

    /** True if this shape describes a contiguous, row-major memory layout. */
    public boolean isContiguous() {
        if (dims.length == 0) return true;
        long expected = 1;
        for (int i = dims.length - 1; i >= 0; i--) {
            if (strides[i] != expected) return false;
            expected *= dims[i];
        }
        return offset == 0;
    }

    // -------------------------------------------------------------------------
    // Shape operations
    // -------------------------------------------------------------------------

    /**
     * Returns the linear offset of the element at the given multi-dimensional index.
     * Supports negative indices per NumPy semantics.
     */
    public long linearIndex(int... indices) {
        if (indices.length != dims.length)
            throw new IllegalArgumentException(
                "Expected " + dims.length + " indices, got " + indices.length);
        long idx = offset;
        for (int i = 0; i < indices.length; i++) {
            int ii = normalizeIndex(indices[i], dims[i]);
            idx += ii * strides[i];
        }
        return idx;
    }

    /**
     * Reshapes to {@code newDims}. At most one dimension may be -1 (inferred).
     * Requires the shape to be contiguous.
     *
     * @throws IllegalStateException  if not contiguous
     * @throws IllegalArgumentException if element counts don't match
     */
    public TensorShape reshape(int... newDims) {
        if (!isContiguous())
            throw new IllegalStateException("Cannot reshape a non-contiguous tensor view; call contiguous() first");

        int inferredAxis = -1;
        long product = 1;
        for (int i = 0; i < newDims.length; i++) {
            if (newDims[i] == -1) {
                if (inferredAxis >= 0)
                    throw new IllegalArgumentException("Only one dimension may be -1 in reshape");
                inferredAxis = i;
            } else {
                if (newDims[i] <= 0)
                    throw new IllegalArgumentException("Reshape dimension must be positive or -1");
                product *= newDims[i];
            }
        }

        int[] resolved = newDims.clone();
        if (inferredAxis >= 0) {
            if (numElements % product != 0)
                throw new IllegalArgumentException(
                    "Cannot infer dimension: " + numElements + " not divisible by " + product);
            resolved[inferredAxis] = (int) (numElements / product);
        } else {
            if (product != numElements)
                throw new IllegalArgumentException(
                    "Reshape: element count mismatch " + numElements + " vs " + product);
        }

        return TensorShape.of(resolved);
    }

    /**
     * Returns a view with dimensions {@code axis} moved to a new position.
     * Does not copy data — the returned shape has non-standard strides.
     */
    public TensorShape transpose(int axis0, int axis1) {
        int a0 = normalizeAxis(axis0);
        int a1 = normalizeAxis(axis1);

        int[]  newDims    = dims.clone();
        long[] newStrides = strides.clone();

        // Swap
        int  tmpD = newDims[a0];   newDims[a0]    = newDims[a1];    newDims[a1]    = tmpD;
        long tmpS = newStrides[a0]; newStrides[a0] = newStrides[a1]; newStrides[a1] = tmpS;

        return new TensorShape(newDims, newStrides, offset, numElements);
    }

    /**
     * Inserts a size-1 dimension at {@code axis}.
     * Used extensively for broadcasting.
     */
    public TensorShape unsqueeze(int axis) {
        int ndim = dims.length;
        int a = axis < 0 ? axis + ndim + 1 : axis;
        if (a < 0 || a > ndim)
            throw new IndexOutOfBoundsException("axis " + axis + " out of range for ndim " + ndim);

        int[]  newDims    = new int[ndim + 1];
        long[] newStrides = new long[ndim + 1];

        System.arraycopy(dims,    0, newDims,    0, a);
        System.arraycopy(strides, 0, newStrides, 0, a);
        newDims[a]    = 1;
        newStrides[a] = a < ndim ? strides[a] : 1;
        System.arraycopy(dims,    a, newDims,    a + 1, ndim - a);
        System.arraycopy(strides, a, newStrides, a + 1, ndim - a);

        return new TensorShape(newDims, newStrides, offset, numElements);
    }

    /** Removes all size-1 dimensions. */
    public TensorShape squeeze() {
        int count = 0;
        for (int d : dims) if (d != 1) count++;
        int[]  newDims    = new int[count];
        long[] newStrides = new long[count];
        int k = 0;
        for (int i = 0; i < dims.length; i++) {
            if (dims[i] != 1) {
                newDims[k]    = dims[i];
                newStrides[k] = strides[i];
                k++;
            }
        }
        return new TensorShape(newDims, newStrides, offset, numElements);
    }

    // -------------------------------------------------------------------------
    // Broadcasting
    // -------------------------------------------------------------------------

    /**
     * Computes the output shape after broadcasting {@code this} against {@code other}.
     * Follows NumPy broadcasting rules: dimensions are right-aligned, and any
     * dimension of size 1 is stretched to match the other.
     *
     * @throws IllegalArgumentException if shapes are not broadcast-compatible
     */
    public TensorShape broadcast(TensorShape other) {
        int ndim = Math.max(this.ndim(), other.ndim());
        int[] result = new int[ndim];

        for (int i = 0; i < ndim; i++) {
            int ia = this.ndim()  - ndim + i;
            int ib = other.ndim() - ndim + i;
            int da = (ia < 0) ? 1 : this.dims[ia];
            int db = (ib < 0) ? 1 : other.dims[ib];

            if (da == db) {
                result[i] = da;
            } else if (da == 1) {
                result[i] = db;
            } else if (db == 1) {
                result[i] = da;
            } else {
                throw new IllegalArgumentException(
                    "Shapes " + this + " and " + other + " are not broadcast-compatible");
            }
        }
        return TensorShape.of(result);
    }

    /** Returns the broadcast strides for {@code this} expanded to {@code targetShape}. */
    public long[] broadcastStrides(TensorShape targetShape) {
        int ndim   = targetShape.ndim();
        long[] out = new long[ndim];
        for (int i = 0; i < ndim; i++) {
            int ia = this.ndim() - ndim + i;
            if (ia < 0 || this.dims[ia] == 1) {
                out[i] = 0;  // broadcast dimension — stride 0 repeats the element
            } else {
                out[i] = this.strides[ia];
            }
        }
        return out;
    }

    // -------------------------------------------------------------------------
    // Equality & display
    // -------------------------------------------------------------------------

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof TensorShape other)) return false;
        return Arrays.equals(dims, other.dims);  // shapes equal iff dims equal
    }

    @Override
    public int hashCode() { return Arrays.hashCode(dims); }

    @Override
    public String toString() {
        return "TensorShape" + Arrays.toString(dims);
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    private static void validateDims(int[] dims) {
        for (int i = 0; i < dims.length; i++) {
            if (dims[i] <= 0)
                throw new IllegalArgumentException("Dimension " + i + " must be positive, got " + dims[i]);
        }
    }

    private static long[] computeContiguousStrides(int[] dims) {
        long[] strides = new long[dims.length];
        if (dims.length == 0) return strides;
        strides[dims.length - 1] = 1;
        for (int i = dims.length - 2; i >= 0; i--) {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        return strides;
    }

    private static long computeNumElements(int[] dims) {
        if (dims.length == 0) return 1;
        long n = 1;
        for (int d : dims) n *= d;
        return n;
    }

    private int normalizeAxis(int axis) {
        int n = dims.length;
        int a = axis < 0 ? axis + n : axis;
        if (a < 0 || a >= n)
            throw new IndexOutOfBoundsException("axis " + axis + " out of range for ndim " + n);
        return a;
    }

    private static int normalizeIndex(int idx, int size) {
        int i = idx < 0 ? idx + size : idx;
        if (i < 0 || i >= size)
            throw new IndexOutOfBoundsException("index " + idx + " out of bounds for size " + size);
        return i;
    }
}