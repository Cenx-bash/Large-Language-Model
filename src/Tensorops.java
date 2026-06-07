package io.github.jllm.core.ops;

import io.github.jllm.core.tensor.Tensor;
import io.github.jllm.core.tensor.TensorShape;

/**
 * Unified interface for all tensor mathematical operations.
 *
 * <h2>Backend dispatch</h2>
 * The framework selects an implementation at startup:
 * <ol>
 *   <li>{@code CudaTensorOps} — CUDA kernels via JNI / Panama FFI (GPU)</li>
 *   <li>{@code VectorApiTensorOps} — JVM Vector API SIMD (CPU, x86/ARM)</li>
 *   <li>{@code ScalarTensorOps} — pure Java scalar fallback (always available)</li>
 * </ol>
 *
 * <h2>Autograd integration</h2>
 * Every method that can participate in backprop returns a {@link Tensor} that has
 * its {@link Tensor.GradFn} set when any input {@code requiresGrad()}.
 * The caller (computation graph engine) is responsible for invoking
 * {@link io.github.jllm.core.autograd.ComputationGraph#backward(Tensor)}.
 *
 * <h2>In-place vs out-of-place</h2>
 * Methods without an "InPlace" suffix always return a new tensor.
 * In-place variants (e.g. {@link #addInPlace}) are provided for hot paths
 * where allocations must be minimised; they must not be used on tensors
 * that require grad (in-place ops break the computation graph).
 */
public interface TensorOps {

    // -------------------------------------------------------------------------
    // Elementwise arithmetic
    // -------------------------------------------------------------------------

    /** Elementwise addition with broadcasting. {@code out = a + b} */
    Tensor add(Tensor a, Tensor b);

    /** Elementwise addition with scalar. {@code out[i] = a[i] + scalar} */
    Tensor add(Tensor a, float scalar);

    /** In-place elementwise addition. Returns {@code a} for chaining. */
    Tensor addInPlace(Tensor a, Tensor b);

    /** Elementwise subtraction with broadcasting. {@code out = a - b} */
    Tensor sub(Tensor a, Tensor b);

    /** Elementwise multiplication with broadcasting. {@code out = a * b} */
    Tensor mul(Tensor a, Tensor b);

    /** Elementwise multiplication by scalar. */
    Tensor mul(Tensor a, float scalar);

    /** Elementwise division with broadcasting. {@code out = a / b} */
    Tensor div(Tensor a, Tensor b);

    /** Elementwise division by scalar. */
    Tensor div(Tensor a, float scalar);

    /** Elementwise negation. {@code out[i] = -a[i]} */
    Tensor neg(Tensor a);

    /** Elementwise absolute value. */
    Tensor abs(Tensor a);

    /** Elementwise square root. */
    Tensor sqrt(Tensor a);

    /** Elementwise natural logarithm. */
    Tensor log(Tensor a);

    /** Elementwise exponential. */
    Tensor exp(Tensor a);

    /** Elementwise power. {@code out[i] = a[i]^exp} */
    Tensor pow(Tensor a, float exp);

    /** Elementwise clamp. */
    Tensor clamp(Tensor a, float min, float max);

    // -------------------------------------------------------------------------
    // Activation functions
    // -------------------------------------------------------------------------

    /** Rectified Linear Unit. {@code max(0, x)} */
    Tensor relu(Tensor x);

    /**
     * Gaussian Error Linear Unit (exact).
     * {@code x * 0.5 * (1 + erf(x / sqrt(2)))}
     */
    Tensor gelu(Tensor x);

    /**
     * Sigmoid Linear Unit / Swish. {@code x * sigmoid(x)}
     */
    Tensor silu(Tensor x);

    /** Sigmoid. {@code 1 / (1 + exp(-x))} */
    Tensor sigmoid(Tensor x);

    /** Softmax along the last dimension. */
    Tensor softmax(Tensor x);

    /** Log-softmax along the last dimension (numerically stable). */
    Tensor logSoftmax(Tensor x);

    // -------------------------------------------------------------------------
    // Linear algebra
    // -------------------------------------------------------------------------

    /**
     * Matrix multiplication. Supports batched matmul.
     * <ul>
     *   <li>2D: {@code [M, K] × [K, N] → [M, N]}</li>
     *   <li>3D: {@code [B, M, K] × [B, K, N] → [B, M, N]}</li>
     *   <li>4D: {@code [B, H, M, K] × [B, H, K, N] → [B, H, M, N]}</li>
     * </ul>
     */
    Tensor matmul(Tensor a, Tensor b);

    /**
     * Fused {@code linear}: {@code x @ weight.T + bias}.
     * {@code bias} may be null for weight-only linear.
     */
    Tensor linear(Tensor x, Tensor weight, Tensor bias);

    /** Outer product. {@code [M] × [N] → [M, N]} */
    Tensor outer(Tensor a, Tensor b);

    /** Dot product of two 1D tensors. */
    Tensor dot(Tensor a, Tensor b);

    // -------------------------------------------------------------------------
    // Reduction operations
    // -------------------------------------------------------------------------

    /** Sum of all elements. */
    Tensor sum(Tensor a);

    /** Sum along {@code axis}. {@code keepDim} retains the reduced dimension as size 1. */
    Tensor sum(Tensor a, int axis, boolean keepDim);

    /** Mean of all elements. */
    Tensor mean(Tensor a);

    /** Mean along {@code axis}. */
    Tensor mean(Tensor a, int axis, boolean keepDim);

    /** Maximum value along {@code axis}. */
    Tensor max(Tensor a, int axis, boolean keepDim);

    /** Minimum value along {@code axis}. */
    Tensor min(Tensor a, int axis, boolean keepDim);

    /** Index of maximum value along {@code axis}. Returns INT64 tensor. */
    Tensor argmax(Tensor a, int axis);

    /** Variance along {@code axis}. {@code unbiased} uses Bessel's correction. */
    Tensor var(Tensor a, int axis, boolean keepDim, boolean unbiased);

    /** L2 norm along {@code axis}. */
    Tensor norm(Tensor a, int axis, boolean keepDim);

    // -------------------------------------------------------------------------
    // Shape / indexing operations
    // -------------------------------------------------------------------------

    /** Concatenates tensors along {@code axis}. All other dims must match. */
    Tensor cat(Tensor[] tensors, int axis);

    /** Splits a tensor into chunks along {@code axis}. */
    Tensor[] split(Tensor a, int splitSize, int axis);

    /** Stacks tensors along a new axis. All tensors must have identical shapes. */
    Tensor stack(Tensor[] tensors, int axis);

    /**
     * Gathers values along {@code axis} using {@code index}.
     * Equivalent to {@code torch.gather}.
     */
    Tensor gather(Tensor input, int axis, Tensor index);

    /**
     * Scatters {@code src} into {@code self} along {@code axis} using {@code index}.
     * Equivalent to {@code torch.scatter_}.
     */
    Tensor scatterAdd(Tensor self, int axis, Tensor index, Tensor src);

    /** Repeats tensor {@code repeats[i]} times along each dimension {@code i}. */
    Tensor tile(Tensor a, int[] repeats);

    // -------------------------------------------------------------------------
    // Normalization kernels
    // -------------------------------------------------------------------------

    /**
     * Layer normalisation over the last dimension.
     *
     * @param x     input tensor
     * @param weight gamma scale parameter
     * @param bias   beta shift parameter (may be null)
     * @param eps    stability epsilon (typically 1e-5)
     */
    Tensor layerNorm(Tensor x, Tensor weight, Tensor bias, float eps);

    /**
     * RMS normalisation (no mean subtraction) — used in LLaMA/Mistral.
     *
     * @param x      input tensor
     * @param weight scale parameter
     * @param eps    stability epsilon (typically 1e-6)
     */
    Tensor rmsNorm(Tensor x, Tensor weight, float eps);

    // -------------------------------------------------------------------------
    // Type / device ops
    // -------------------------------------------------------------------------

    /**
     * Converts a tensor to the target dtype.
     * If already the target dtype, may return the same tensor.
     */
    Tensor cast(Tensor a, io.github.jllm.core.dtype.DType targetDtype);

    /**
     * Detaches a tensor from the computation graph.
     * Returns a tensor sharing the same data but with {@code requiresGrad = false}.
     */
    Tensor detach(Tensor a);

    // -------------------------------------------------------------------------
    // Backend identification
    // -------------------------------------------------------------------------

    /** Human-readable backend name, e.g. "CUDA", "VectorAPI", "Scalar". */
    String backendName();

    /** Returns true if this backend supports in-place GPU operations. */
    default boolean supportsGpu() { return false; }
}