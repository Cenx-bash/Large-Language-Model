package io.github.jllm.core.dtype;

/**
 * Bit-exact conversion utilities between FP32, FP16, and BF16.
 *
 * <p>The JVM has no native half-precision type. We store FP16 and BF16 values
 * as {@code short} bit patterns and convert on demand. These routines are used
 * in the tensor serialization/deserialization paths and by scalar fallbacks in
 * the math engine; hot paths use Vector API or CUDA intrinsics instead.
 *
 * <p>Implementation notes:
 * <ul>
 *   <li>BF16 conversion is trivial: drop the low 16 bits of the FP32 mantissa
 *       (with round-to-nearest-even to minimise error accumulation).</li>
 *   <li>FP16 conversion is more involved because FP16 has a different exponent
 *       bias (15 vs 127) and a smaller mantissa (10 vs 23 bits).</li>
 *   <li>Both handle NaN, ±Inf, and subnormals correctly.</li>
 * </ul>
 */
public final class HalfPrecision {

    private HalfPrecision() {}

    // -------------------------------------------------------------------------
    // BF16 ↔ FP32
    // -------------------------------------------------------------------------

    /**
     * Converts a FP32 value to its BF16 bit pattern (stored in a {@code short}).
     * Uses round-to-nearest-even to reduce systematic bias.
     */
    public static short floatToBf16(float v) {
        int bits = Float.floatToRawIntBits(v);

        // Propagate NaN bits rather than silently converting to a different NaN.
        if ((bits & 0x7F800000) == 0x7F800000 && (bits & 0x007FFFFF) != 0) {
            // NaN: preserve sign and force at least one mantissa bit set in bf16
            return (short) ((bits >>> 16) | 0x0040);
        }

        // Round-to-nearest-even: inspect bit 15 (first dropped bit) and bits 0-14
        int roundBit  = (bits >>> 15) & 1;
        int stickyBit = (bits & 0x7FFF) != 0 ? 1 : 0;
        int lsb       = (bits >>> 16) & 1;

        int rounded = bits + (roundBit & (stickyBit | lsb)) * 0x8000;
        return (short) (rounded >>> 16);
    }

    /**
     * Reconstructs a FP32 value from a BF16 bit pattern.
     * The conversion is lossless for values representable in BF16.
     */
    public static float bf16ToFloat(short bf16) {
        // Simply left-shift 16 bits; the high 16 bits are already FP32-compatible.
        return Float.intBitsToFloat(((int) bf16 & 0xFFFF) << 16);
    }

    // -------------------------------------------------------------------------
    // FP16 ↔ FP32
    // -------------------------------------------------------------------------

    private static final int FP16_EXP_BIAS  = 15;
    private static final int FP32_EXP_BIAS  = 127;
    private static final int FP16_MANT_BITS = 10;
    private static final int FP32_MANT_BITS = 23;
    private static final int FP16_EXP_BITS  = 5;

    /**
     * Converts a FP32 value to its IEEE 754 FP16 bit pattern.
     * Subnormals, ±Inf, and NaN are handled correctly.
     */
    public static short floatToFp16(float v) {
        int bits = Float.floatToRawIntBits(v);

        int sign     = (bits >>> 31) & 1;
        int exp32    = (bits >>> FP32_MANT_BITS) & 0xFF;
        int mant32   = bits & 0x007FFFFF;

        // Special cases
        if (exp32 == 0xFF) {
            // Infinity or NaN
            int mant16 = (mant32 != 0) ? (1 << (FP16_MANT_BITS - 1)) : 0; // quiet NaN
            return (short) ((sign << 15) | (0x1F << FP16_MANT_BITS) | mant16);
        }

        int exp16 = exp32 - FP32_EXP_BIAS + FP16_EXP_BIAS;

        if (exp16 >= 31) {
            // Overflow → Infinity
            return (short) ((sign << 15) | (0x1F << FP16_MANT_BITS));
        }

        if (exp16 <= 0) {
            // Underflow → subnormal or zero
            if (exp16 < -10) {
                return (short) (sign << 15); // flush to zero
            }
            // Shift mantissa to form subnormal
            int shift   = 1 - exp16;
            int mant16  = (mant32 | 0x00800000) >>> (FP32_MANT_BITS - FP16_MANT_BITS + shift);
            // Round-to-nearest-even
            int round   = (mant32 >>> (FP32_MANT_BITS - FP16_MANT_BITS + shift - 1)) & 1;
            return (short) ((sign << 15) | (mant16 + round));
        }

        // Normal number: truncate mantissa with round-to-nearest-even
        int mantShift = FP32_MANT_BITS - FP16_MANT_BITS;
        int mant16    = mant32 >>> mantShift;
        int roundBit  = (mant32 >>> (mantShift - 1)) & 1;
        int stickyBit = (mant32 & ((1 << (mantShift - 1)) - 1)) != 0 ? 1 : 0;
        int lsb       = mant16 & 1;
        mant16 += roundBit & (stickyBit | lsb);

        if (mant16 >= (1 << FP16_MANT_BITS)) {
            // Rounding overflowed the mantissa — increment exponent
            mant16 = 0;
            exp16++;
            if (exp16 >= 31) {
                return (short) ((sign << 15) | (0x1F << FP16_MANT_BITS));
            }
        }

        return (short) ((sign << 15) | (exp16 << FP16_MANT_BITS) | mant16);
    }

    /**
     * Reconstructs a FP32 value from an IEEE 754 FP16 bit pattern.
     */
    public static float fp16ToFloat(short fp16) {
        int h    = (int) fp16 & 0xFFFF;
        int sign = (h >>> 15) & 1;
        int exp  = (h >>> FP16_MANT_BITS) & 0x1F;
        int mant = h & ((1 << FP16_MANT_BITS) - 1);

        if (exp == 0x1F) {
            // Infinity or NaN
            int mant32 = (mant != 0) ? (mant << (FP32_MANT_BITS - FP16_MANT_BITS)) | 0x00400000 : 0;
            return Float.intBitsToFloat((sign << 31) | (0xFF << FP32_MANT_BITS) | mant32);
        }

        if (exp == 0) {
            if (mant == 0) {
                return Float.intBitsToFloat(sign << 31); // ±0
            }
            // Subnormal: normalise
            int shift = Integer.numberOfLeadingZeros(mant) - (32 - FP16_MANT_BITS);
            mant  = (mant << shift) & ((1 << FP16_MANT_BITS) - 1);
            exp   = 1 - shift;
        }

        int exp32  = exp - FP16_EXP_BIAS + FP32_EXP_BIAS;
        int mant32 = mant << (FP32_MANT_BITS - FP16_MANT_BITS);
        return Float.intBitsToFloat((sign << 31) | (exp32 << FP32_MANT_BITS) | mant32);
    }

    // -------------------------------------------------------------------------
    // Bulk conversion (scalar fallback — hot path uses Vector API)
    // -------------------------------------------------------------------------

    /** Converts a float array to BF16 bit patterns stored in a short array. */
    public static short[] floatArrayToBf16(float[] src) {
        short[] dst = new short[src.length];
        for (int i = 0; i < src.length; i++) {
            dst[i] = floatToBf16(src[i]);
        }
        return dst;
    }

    /** Converts BF16 bit patterns from a short array to floats. */
    public static float[] bf16ArrayToFloat(short[] src) {
        float[] dst = new float[src.length];
        for (int i = 0; i < src.length; i++) {
            dst[i] = bf16ToFloat(src[i]);
        }
        return dst;
    }

    /** Converts a float array to FP16 bit patterns stored in a short array. */
    public static short[] floatArrayToFp16(float[] src) {
        short[] dst = new short[src.length];
        for (int i = 0; i < src.length; i++) {
            dst[i] = floatToFp16(src[i]);
        }
        return dst;
    }

    /** Converts FP16 bit patterns from a short array to floats. */
    public static float[] fp16ArrayToFloat(short[] src) {
        float[] dst = new float[src.length];
        for (int i = 0; i < src.length; i++) {
            dst[i] = fp16ToFloat(src[i]);
        }
        return dst;
    }
}