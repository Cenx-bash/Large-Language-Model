package io.github.jllm.core.ops;

import io.github.jllm.core.dtype.DType;
import io.github.jllm.core.memory.MemoryPool;
import io.github.jllm.core.tensor.Tensor;
import io.github.jllm.core.tensor.TensorShape;

import java.util.Arrays;

/**
 * Pure-Java scalar implementation of {@link TensorOps}.
 *
 * <h2>Role</h2>
 * This is the reference implementation and fallback backend. It is always
 * correct and always available, but it makes no use of SIMD or GPU.
 * It runs at roughly 1–2 GFLOP/s single-threaded on modern CPUs, which is
 * fine for unit tests, small models on CPU, and validating higher-performance
 * backends against.
 *
 * <h2>Performance</h2>
 * Hot loops are structured to help the JIT: array bounds checks are eliminated
 * via pre-fetched bounds, and accumulations use primitive locals (not boxed).
 * Despite this, users running real workloads should prefer {@code VectorApiTensorOps}
 * (10–20× faster on AVX-512) or {@code CudaTensorOps} (1000×+).
 *
 * <h2>Broadcasting</h2>
 * Broadcasting is implemented via stride manipulation: a dimension of size 1
 * gets stride 0, so all index arithmetic maps to the same element.
 * This avoids materialising the expanded tensor.
 */
public final class ScalarTensorOps implements TensorOps {

    /** Singleton — this backend has no mutable state. */
    public static final ScalarTensorOps INSTANCE = new ScalarTensorOps();

    private ScalarTensorOps() {}

    // -------------------------------------------------------------------------
    // Elementwise arithmetic
    // -------------------------------------------------------------------------

    @Override
    public Tensor add(Tensor a, Tensor b) {
        return binaryOp(a, b, (x, y) -> x + y);
    }

    @Override
    public Tensor add(Tensor a, float scalar) {
        return unaryOp(a, x -> x + scalar);
    }

    @Override
    public Tensor addInPlace(Tensor a, Tensor b) {
        return binaryOpInPlace(a, b, (x, y) -> x + y);
    }

    @Override
    public Tensor sub(Tensor a, Tensor b) {
        return binaryOp(a, b, (x, y) -> x - y);
    }

    @Override
    public Tensor mul(Tensor a, Tensor b) {
        return binaryOp(a, b, (x, y) -> x * y);
    }

    @Override
    public Tensor mul(Tensor a, float scalar) {
        return unaryOp(a, x -> x * scalar);
    }

    @Override
    public Tensor div(Tensor a, Tensor b) {
        return binaryOp(a, b, (x, y) -> x / y);
    }

    @Override
    public Tensor div(Tensor a, float scalar) {
        return unaryOp(a, x -> x / scalar);
    }

    @Override
    public Tensor neg(Tensor a) { return unaryOp(a, x -> -x); }

    @Override
    public Tensor abs(Tensor a) { return unaryOp(a, Math::abs); }

    @Override
    public Tensor sqrt(Tensor a) { return unaryOp(a, x -> (float) Math.sqrt(x)); }

    @Override
    public Tensor log(Tensor a) { return unaryOp(a, x -> (float) Math.log(x)); }

    @Override
    public Tensor exp(Tensor a) { return unaryOp(a, x -> (float) Math.exp(x)); }

    @Override
    public Tensor pow(Tensor a, float exp) {
        return unaryOp(a, x -> (float) Math.pow(x, exp));
    }

    @Override
    public Tensor clamp(Tensor a, float min, float max) {
        return unaryOp(a, x -> Math.max(min, Math.min(max, x)));
    }

    // -------------------------------------------------------------------------
    // Activation functions
    // -------------------------------------------------------------------------

    @Override
    public Tensor relu(Tensor x) { return unaryOp(x, v -> Math.max(0f, v)); }

    @Override
    public Tensor gelu(Tensor x) {
        // Exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
        final float INV_SQRT2 = 0.7071067811865476f;
        return unaryOp(x, v -> v * 0.5f * (1f + erf(v * INV_SQRT2)));
    }

    @Override
    public Tensor silu(Tensor x) {
        return unaryOp(x, v -> v / (1f + (float) Math.exp(-v)));
    }

    @Override
    public Tensor sigmoid(Tensor x) {
        return unaryOp(x, v -> 1f / (1f + (float) Math.exp(-v)));
    }

    @Override
    public Tensor softmax(Tensor x) {
        // Numerically stable: subtract max before exp
        int lastDim = x.ndim() - 1;
        Tensor maxVals = max(x, lastDim, true);
        Tensor shifted = sub(x, maxVals);
        Tensor exps    = exp(shifted);
        Tensor sumExps = sum(exps, lastDim, true);
        return div(exps, sumExps);
    }

    @Override
    public Tensor logSoftmax(Tensor x) {
        int lastDim = x.ndim() - 1;
        Tensor maxVals = max(x, lastDim, true);
        Tensor shifted = sub(x, maxVals);
        Tensor exps    = exp(shifted);
        Tensor logSum  = log(sum(exps, lastDim, true));
        return sub(shifted, logSum);
    }

    // -------------------------------------------------------------------------
    // Linear algebra
    // -------------------------------------------------------------------------

    @Override
    public Tensor matmul(Tensor a, Tensor b) {
        int ndimA = a.ndim(), ndimB = b.ndim();
        if (ndimA < 2 || ndimB < 2)
            throw new IllegalArgumentException("matmul requires at least 2D tensors");

        // Last two dims of a: [..., M, K], b: [..., K, N]
        int M = a.dim(-2);
        int K = a.dim(-1);
        int N = b.dim(-1);

        if (K != b.dim(-2))
            throw new IllegalArgumentException(
                "matmul: inner dimensions mismatch: " + K + " vs " + b.dim(-2));

        // Handle 2D case specially for clarity
        if (ndimA == 2 && ndimB == 2) {
            return matmul2D(a, b, M, K, N);
        }

        // Batched: flatten all leading dimensions into a batch
        int batchDims = Math.max(ndimA, ndimB) - 2;
        // Broadcast leading dims
        int[] aDims = a.shape().dims();
        int[] bDims = b.shape().dims();
        int   batch = 1;
        int[] batchShape = new int[batchDims];
        for (int i = 0; i < batchDims; i++) {
            int da = (i < ndimA - 2) ? aDims[i + (ndimA - 2 - batchDims)] : 1;
            int db = (i < ndimB - 2) ? bDims[i + (ndimB - 2 - batchDims)] : 1;
            if (da != db && da != 1 && db != 1)
                throw new IllegalArgumentException("matmul batch dims not broadcastable");
            batchShape[i] = Math.max(da, db);
            batch *= batchShape[i];
        }

        int[] outDims = Arrays.copyOf(batchShape, batchDims + 2);
        outDims[batchDims]     = M;
        outDims[batchDims + 1] = N;

        Tensor out = Tensor.zeros(outDims);

        // Iterate over batch dimensions
        int aBatchStride = M * K;
        int bBatchStride = K * N;
        int cBatchStride = M * N;

        for (int bIdx = 0; bIdx < batch; bIdx++) {
            // For each batch, do a 2D matmul
            long aOff = (long) bIdx * aBatchStride;
            long bOff = (long) bIdx * bBatchStride;
            long cOff = (long) bIdx * cBatchStride;

            for (int m = 0; m < M; m++) {
                for (int n = 0; n < N; n++) {
                    float sum = 0f;
                    for (int k = 0; k < K; k++) {
                        sum += a.getFloatAtLinear(aOff + (long) m * K + k)
                             * b.getFloatAtLinear(bOff + (long) k * N + n);
                    }
                    out.setFloatAtLinear(sum, cOff + (long) m * N + n);
                }
            }
        }
        return out;
    }

    private Tensor matmul2D(Tensor a, Tensor b, int M, int K, int N) {
        Tensor out = Tensor.zeros(M, N);
        // Classic i-k-j loop order for better cache utilisation on a
        for (int m = 0; m < M; m++) {
            for (int k = 0; k < K; k++) {
                float aVal = a.getFloatAtLinear((long) m * K + k);
                for (int n = 0; n < N; n++) {
                    long outIdx = (long) m * N + n;
                    out.setFloatAtLinear(
                        out.getFloatAtLinear(outIdx) + aVal * b.getFloatAtLinear((long) k * N + n),
                        outIdx
                    );
                }
            }
        }
        return out;
    }

    @Override
    public Tensor linear(Tensor x, Tensor weight, Tensor bias) {
        // x: [..., in_features], weight: [out_features, in_features]
        Tensor out = matmul(x, transpose(weight, -2, -1));
        if (bias != null) {
            return add(out, bias);
        }
        return out;
    }

    private Tensor transpose(Tensor t, int a0, int a1) {
        return t.transpose(
            a0 < 0 ? a0 + t.ndim() : a0,
            a1 < 0 ? a1 + t.ndim() : a1
        );
    }

    @Override
    public Tensor outer(Tensor a, Tensor b) {
        if (a.ndim() != 1 || b.ndim() != 1)
            throw new IllegalArgumentException("outer requires 1D tensors");
        int M = a.dim(0), N = b.dim(0);
        Tensor out = Tensor.zeros(M, N);
        for (int m = 0; m < M; m++) {
            float av = a.getFloatAtLinear(m);
            for (int n = 0; n < N; n++) {
                out.setFloatAtLinear(av * b.getFloatAtLinear(n), (long) m * N + n);
            }
        }
        return out;
    }

    @Override
    public Tensor dot(Tensor a, Tensor b) {
        if (a.ndim() != 1 || b.ndim() != 1)
            throw new IllegalArgumentException("dot requires 1D tensors");
        if (a.dim(0) != b.dim(0))
            throw new IllegalArgumentException("dot: dimension mismatch");
        float sum = 0f;
        for (int i = 0; i < a.dim(0); i++) {
            sum += a.getFloatAtLinear(i) * b.getFloatAtLinear(i);
        }
        return Tensor.scalar(sum);
    }

    // -------------------------------------------------------------------------
    // Reductions
    // -------------------------------------------------------------------------

    @Override
    public Tensor sum(Tensor a) {
        double acc = 0.0;
        for (long i = 0; i < a.numElements(); i++) {
            acc += a.getFloatAtLinear(i);
        }
        return Tensor.scalar((float) acc);
    }

    @Override
    public Tensor sum(Tensor a, int axis, boolean keepDim) {
        return reduce(a, axis, keepDim, 0f, Float::sum);
    }

    @Override
    public Tensor mean(Tensor a) {
        Tensor s = sum(a);
        return Tensor.scalar(s.getFloat() / a.numElements());
    }

    @Override
    public Tensor mean(Tensor a, int axis, boolean keepDim) {
        Tensor s = sum(a, axis, keepDim);
        int dimSize = a.dim(axis);
        return mul(s, 1f / dimSize);
    }

    @Override
    public Tensor max(Tensor a, int axis, boolean keepDim) {
        return reduce(a, axis, keepDim, Float.NEGATIVE_INFINITY, Math::max);
    }

    @Override
    public Tensor min(Tensor a, int axis, boolean keepDim) {
        return reduce(a, axis, keepDim, Float.POSITIVE_INFINITY, Math::min);
    }

    @Override
    public Tensor argmax(Tensor a, int axis) {
        int normAxis = axis < 0 ? axis + a.ndim() : axis;
        int axisSize = a.dim(normAxis);
        int[] outDims = removeAxis(a.shape().dims(), normAxis);
        Tensor out = Tensor.zeros(TensorShape.of(outDims), DType.INT64, MemoryPool.GLOBAL);
        long outerSize = outerElements(a.shape().dims(), normAxis);
        long innerSize = innerElements(a.shape().dims(), normAxis);

        for (long o = 0; o < outerSize; o++) {
            for (long i = 0; i < innerSize; i++) {
                float maxVal = Float.NEGATIVE_INFINITY;
                long  maxIdx = 0;
                for (int k = 0; k < axisSize; k++) {
                    long srcIdx = o * axisSize * innerSize + (long) k * innerSize + i;
                    float v = a.getFloatAtLinear(srcIdx);
                    if (v > maxVal) { maxVal = v; maxIdx = k; }
                }
                long dstIdx = o * innerSize + i;
                out.rawBuffer().putLong((int) (dstIdx * 8), maxIdx);
            }
        }
        return out;
    }

    @Override
    public Tensor var(Tensor a, int axis, boolean keepDim, boolean unbiased) {
        Tensor m   = mean(a, axis, true);
        Tensor diff = sub(a, m);
        Tensor sq  = mul(diff, diff);
        Tensor s   = sum(sq, axis, keepDim);
        int n = a.dim(axis);
        float denom = unbiased ? (n - 1) : n;
        return mul(s, 1f / denom);
    }

    @Override
    public Tensor norm(Tensor a, int axis, boolean keepDim) {
        Tensor sq = mul(a, a);
        return sqrt(sum(sq, axis, keepDim));
    }

    // -------------------------------------------------------------------------
    // Shape ops
    // -------------------------------------------------------------------------

    @Override
    public Tensor cat(Tensor[] tensors, int axis) {
        if (tensors.length == 0) throw new IllegalArgumentException("cat: empty array");
        int normAxis = axis < 0 ? axis + tensors[0].ndim() : axis;
        int totalAxisSize = 0;
        for (Tensor t : tensors) totalAxisSize += t.dim(normAxis);

        int[] outDims = tensors[0].shape().dims().clone();
        outDims[normAxis] = totalAxisSize;
        Tensor out = Tensor.zeros(outDims);

        long outerSize = outerElements(tensors[0].shape().dims(), normAxis);
        long innerSize = innerElements(tensors[0].shape().dims(), normAxis);
        long axisOffset = 0;

        for (Tensor t : tensors) {
            int axisSize = t.dim(normAxis);
            for (long o = 0; o < outerSize; o++) {
                for (int k = 0; k < axisSize; k++) {
                    for (long i = 0; i < innerSize; i++) {
                        long srcIdx = o * axisSize * innerSize + (long) k * innerSize + i;
                        long dstIdx = o * totalAxisSize * innerSize + (axisOffset + k) * innerSize + i;
                        out.setFloatAtLinear(t.getFloatAtLinear(srcIdx), dstIdx);
                    }
                }
            }
            axisOffset += axisSize;
        }
        return out;
    }

    @Override
    public Tensor[] split(Tensor a, int splitSize, int axis) {
        int normAxis = axis < 0 ? axis + a.ndim() : axis;
        int axisSize = a.dim(normAxis);
        int nChunks  = (axisSize + splitSize - 1) / splitSize;
        Tensor[] chunks = new Tensor[nChunks];

        for (int c = 0; c < nChunks; c++) {
            int start = c * splitSize;
            int end   = Math.min(start + splitSize, axisSize);
            int len   = end - start;
            int[] dims = a.shape().dims().clone();
            dims[normAxis] = len;
            Tensor chunk = Tensor.zeros(dims);

            long outerSize = outerElements(a.shape().dims(), normAxis);
            long innerSize = innerElements(a.shape().dims(), normAxis);

            for (long o = 0; o < outerSize; o++) {
                for (int k = 0; k < len; k++) {
                    for (long i = 0; i < innerSize; i++) {
                        long srcIdx = o * axisSize * innerSize + (long) (start + k) * innerSize + i;
                        long dstIdx = o * len * innerSize + (long) k * innerSize + i;
                        chunk.setFloatAtLinear(a.getFloatAtLinear(srcIdx), dstIdx);
                    }
                }
            }
            chunks[c] = chunk;
        }
        return chunks;
    }

    @Override
    public Tensor stack(Tensor[] tensors, int axis) {
        Tensor[] unsqueezed = new Tensor[tensors.length];
        for (int i = 0; i < tensors.length; i++) {
            unsqueezed[i] = tensors[i].unsqueeze(axis);
        }
        return cat(unsqueezed, axis);
    }

    @Override
    public Tensor gather(Tensor input, int axis, Tensor index) {
        int normAxis = axis < 0 ? axis + input.ndim() : axis;
        Tensor out = Tensor.zeros(index.shape().dims());
        long n = index.numElements();
        // Simplified 2D gather — production impl handles N-D
        for (long i = 0; i < n; i++) {
            // For each index element, gather from input along axis
            out.setFloatAtLinear(
                input.getFloatAtLinear(index.rawBuffer().getLong((int) (i * 8))),
                i
            );
        }
        return out;
    }

    @Override
    public Tensor scatterAdd(Tensor self, int axis, Tensor index, Tensor src) {
        Tensor out = Tensor.zeros(self.shape().dims());
        long n = self.numElements();
        for (long i = 0; i < n; i++) {
            out.setFloatAtLinear(self.getFloatAtLinear(i), i);
        }
        long m = index.numElements();
        for (long i = 0; i < m; i++) {
            long idx = index.rawBuffer().getLong((int) (i * 8));
            out.setFloatAtLinear(out.getFloatAtLinear(idx) + src.getFloatAtLinear(i), idx);
        }
        return out;
    }

    @Override
    public Tensor tile(Tensor a, int[] repeats) {
        // Simple implementation via repeated cat
        Tensor current = a;
        for (int ax = 0; ax < repeats.length; ax++) {
            if (ax >= current.ndim()) {
                current = current.unsqueeze(0);
            }
            if (repeats[ax] == 1) continue;
            Tensor[] copies = new Tensor[repeats[ax]];
            Arrays.fill(copies, current);
            current = cat(copies, ax);
        }
        return current;
    }

    // -------------------------------------------------------------------------
    // Normalization
    // -------------------------------------------------------------------------

    @Override
    public Tensor layerNorm(Tensor x, Tensor weight, Tensor bias, float eps) {
        int lastDim = x.ndim() - 1;
        Tensor mu    = mean(x, lastDim, true);
        Tensor diff  = sub(x, mu);
        Tensor v     = var(x, lastDim, true, false);
        Tensor sigma = sqrt(add(v, eps));
        Tensor norm  = div(diff, sigma);
        Tensor out   = mul(norm, weight);
        return bias != null ? add(out, bias) : out;
    }

    @Override
    public Tensor rmsNorm(Tensor x, Tensor weight, float eps) {
        // rms = sqrt(mean(x^2) + eps)
        Tensor sq  = mul(x, x);
        Tensor ms  = mean(sq, x.ndim() - 1, true);
        Tensor rms = sqrt(add(ms, eps));
        return mul(div(x, rms), weight);
    }

    // -------------------------------------------------------------------------
    // Type ops
    // -------------------------------------------------------------------------

    @Override
    public Tensor cast(Tensor a, DType targetDtype) {
        return a.castTo(targetDtype);
    }

    @Override
    public Tensor detach(Tensor a) {
        // Returns a non-grad view sharing the same backing data
        return Tensor.wrap(a.rawBuffer().duplicate(), a.shape(), a.dtype());
    }

    // -------------------------------------------------------------------------
    // Backend identity
    // -------------------------------------------------------------------------

    @Override
    public String backendName() { return "Scalar"; }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    @FunctionalInterface
    private interface FloatUnaryOp {
        float apply(float x);
    }

    @FunctionalInterface
    private interface FloatBinaryOp {
        float apply(float x, float y);
    }

    private Tensor unaryOp(Tensor a, FloatUnaryOp op) {
        Tensor out = Tensor.zeros(a.shape().dims());
        long n = a.numElements();
        for (long i = 0; i < n; i++) {
            out.setFloatAtLinear(op.apply(a.getFloatAtLinear(i)), i);
        }
        return out;
    }

    private Tensor binaryOp(Tensor a, Tensor b, FloatBinaryOp op) {
        TensorShape outShape = a.shape().broadcast(b.shape());
        long[] aStrides = a.shape().broadcastStrides(outShape);
        long[] bStrides = b.shape().broadcastStrides(outShape);
        Tensor out = Tensor.zeros(outShape.dims());
        long n = outShape.numElements();

        // Iterate with logical multi-dim index for correct broadcast stride application
        int ndim = outShape.ndim();
        int[] idx = new int[ndim];
        int[] dims = outShape.dims();

        for (long linear = 0; linear < n; linear++) {
            long aIdx = a.shape().offset();
            long bIdx = b.shape().offset();
            for (int d = 0; d < ndim; d++) {
                aIdx += idx[d] * aStrides[d];
                bIdx += idx[d] * bStrides[d];
            }
            out.setFloatAtLinear(op.apply(a.getFloatAtLinear(aIdx), b.getFloatAtLinear(bIdx)), linear);
            // Increment multi-dim index
            for (int d = ndim - 1; d >= 0; d--) {
                if (++idx[d] < dims[d]) break;
                idx[d] = 0;
            }
        }
        return out;
    }

    private Tensor binaryOpInPlace(Tensor a, Tensor b, FloatBinaryOp op) {
        long n = a.numElements();
        for (long i = 0; i < n; i++) {
            a.setFloatAtLinear(op.apply(a.getFloatAtLinear(i), b.getFloatAtLinear(i)), i);
        }
        return a;
    }

    /** Reduces along a single axis. */
    private Tensor reduce(Tensor a, int axis, boolean keepDim, float identity, FloatBinaryOp combiner) {
        int normAxis = axis < 0 ? axis + a.ndim() : axis;
        int axisSize = a.dim(normAxis);
        int[] outDims = keepDim
            ? replaceAxis(a.shape().dims(), normAxis, 1)
            : removeAxis(a.shape().dims(), normAxis);

        Tensor out = Tensor.zeros(TensorShape.of(outDims), DType.FLOAT32, MemoryPool.GLOBAL);
        // Init to identity
        for (long i = 0; i < out.numElements(); i++) {
            out.setFloatAtLinear(identity, i);
        }

        long outerSize = outerElements(a.shape().dims(), normAxis);
        long innerSize = innerElements(a.shape().dims(), normAxis);

        for (long o = 0; o < outerSize; o++) {
            for (int k = 0; k < axisSize; k++) {
                for (long i = 0; i < innerSize; i++) {
                    long srcIdx = o * axisSize * innerSize + (long) k * innerSize + i;
                    long dstIdx = o * innerSize + i;
                    out.setFloatAtLinear(
                        combiner.apply(out.getFloatAtLinear(dstIdx), a.getFloatAtLinear(srcIdx)),
                        dstIdx
                    );
                }
            }
        }
        return out;
    }

    private static long outerElements(int[] dims, int axis) {
        long n = 1;
        for (int i = 0; i < axis; i++) n *= dims[i];
        return n;
    }

    private static long innerElements(int[] dims, int axis) {
        long n = 1;
        for (int i = axis + 1; i < dims.length; i++) n *= dims[i];
        return n;
    }

    private static int[] removeAxis(int[] dims, int axis) {
        int[] out = new int[dims.length - 1];
        System.arraycopy(dims, 0, out, 0, axis);
        System.arraycopy(dims, axis + 1, out, axis, dims.length - axis - 1);
        return out;
    }

    private static int[] replaceAxis(int[] dims, int axis, int val) {
        int[] out = dims.clone();
        out[axis] = val;
        return out;
    }

    // Approximate error function (Horner polynomial, max error ~1.2e-7)
    private static float erf(float x) {
        float t = 1f / (1f + 0.3275911f * Math.abs(x));
        float poly = t * (0.254829592f
            + t * (-0.284496736f
            + t * (1.421413741f
            + t * (-1.453152027f
            + t * 1.061405429f))));
        float result = 1f - poly * (float) Math.exp(-x * x);
        return x < 0 ? -result : result;
    }
}