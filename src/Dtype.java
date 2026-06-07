package io.github.jllm.core.dtype;

/**
 * Enumerates all numeric data types supported by the tensor engine.
 *
 * <p>Each dtype tracks its byte width, whether it is floating-point, and
 * whether it requires special handling (e.g. BF16 has no native JVM type).
 * The ordering mirrors PyTorch's conventions to ease porting of model configs.
 *
 * <p>Quantized types (INT4, INT8) store their values packed into byte arrays;
 * arithmetic is always dequantized to FP32 unless a fused kernel is available.
 */
public enum DType {

    /** 32-bit IEEE 754 float. The default compute type. */
    FLOAT32(4, true, false),

    /**
     * 16-bit IEEE 754 half-precision float.
     * JVM has no native FP16 arithmetic; values are stored as {@code short}
     * bit patterns and converted to/from FP32 on every operation unless a
     * hardware kernel (cuBLAS, Vector API VNNI) handles them in-place.
     */
    FLOAT16(2, true, false),

    /**
     * 16-bit Brain Float (Google TPU format).
     * Same 8-bit exponent as FP32, truncated 7-bit mantissa.
     * Preferred for training because it covers the same range as FP32.
     * Stored as {@code short} bit patterns.
     */
    BFLOAT16(2, true, false),

    /** 8-bit signed integer. Used for post-training quantization (PTQ). */
    INT8(1, false, true),

    /**
     * 4-bit integer, stored two-per-byte (nibble packing).
     * {@link #byteWidth()} returns 1 but logical element width is 0.5 bytes;
     * callers must account for this when allocating buffers.
     */
    INT4(1, false, true),  // logical: 0.5 bytes/element — buffer = ceil(n/2)

    /** 32-bit signed integer. Used for token IDs and shape arithmetic. */
    INT32(4, false, false),

    /** 64-bit signed integer. Used for position indices on very long sequences. */
    INT64(8, false, false);

    private final int byteWidth;
    private final boolean floatingPoint;
    private final boolean quantized;

    DType(int byteWidth, boolean floatingPoint, boolean quantized) {
        this.byteWidth = byteWidth;
        this.floatingPoint = floatingPoint;
        this.quantized = quantized;
    }

    /** Bytes consumed by a single element of this dtype in memory. */
    public int byteWidth() { return byteWidth; }

    /** True for FLOAT32, FLOAT16, BFLOAT16. */
    public boolean isFloatingPoint() { return floatingPoint; }

    /** True for INT8 and INT4 (quantization formats). */
    public boolean isQuantized() { return quantized; }

    /**
     * Computes the number of bytes required to store {@code elementCount}
     * elements of this dtype, rounding INT4 up to the nearest byte.
     */
    public long bufferBytes(long elementCount) {
        if (this == INT4) {
            return (elementCount + 1) / 2;
        }
        return elementCount * byteWidth;
    }

    /**
     * Returns the "promoted" dtype for mixed-precision arithmetic.
     * E.g. FLOAT16 + FLOAT16 → FLOAT32 for accumulation.
     */
    public DType accumulationType() {
        return switch (this) {
            case FLOAT16, BFLOAT16 -> FLOAT32;
            case INT8, INT4       -> INT32;
            default               -> this;
        };
    }

    /** Parses a string like "fp32", "bf16", "int8" (case-insensitive). */
    public static DType fromString(String s) {
        return switch (s.toLowerCase().replaceAll("[_\\-]", "")) {
            case "fp32", "float32", "f32" -> FLOAT32;
            case "fp16", "float16", "f16" -> FLOAT16;
            case "bf16", "bfloat16"       -> BFLOAT16;
            case "int8", "i8", "q8"       -> INT8;
            case "int4", "i4", "q4"       -> INT4;
            case "int32", "i32"           -> INT32;
            case "int64", "i64", "long"   -> INT64;
            default -> throw new IllegalArgumentException("Unknown dtype: " + s);
        };
    }
}