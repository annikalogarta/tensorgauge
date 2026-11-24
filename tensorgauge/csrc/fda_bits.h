#pragma once

#include <stdint.h>

#ifdef __CUDACC__
#define TG_FDA_INLINE __host__ __device__ inline
#else
#define TG_FDA_INLINE inline
#endif

namespace tensorgauge {

constexpr int max_cuda_frac_bits = 55;
constexpr int max_group_size = 64;
constexpr uint32_t sign_bit = 0x80000000u;
constexpr uint32_t infinity = 0x7f800000u;
constexpr uint32_t fraction_mask = 0x007fffffu;
constexpr uint32_t quiet_nan = 0x7fc00000u;
constexpr int no_exponent = -256;

TG_FDA_INLINE int half_units(uint8_t code) {
    const int magnitude_code = code & 7;
    const int magnitude = magnitude_code < 2
        ? magnitude_code : (2 + (magnitude_code & 1)) << (magnitude_code / 2 - 1);
    return (code & 8) ? -magnitude : magnitude;
}

TG_FDA_INLINE int highest_bit(uint64_t value) {
#ifdef __CUDA_ARCH__
    return 63 - __clzll(value);
#else
    int bit = -1;
    for (; value != 0; value >>= 1) ++bit;
    return bit;
#endif
}

TG_FDA_INLINE uint64_t round_shift(uint64_t magnitude, int shift) {
    if (shift <= 0) return magnitude << -shift;
    // The signed-sum bound puts the halfway point out of range for these shifts.
    if (shift >= 64) return 0;
    const uint64_t retained = magnitude >> shift;
    const uint64_t remainder = magnitude - (retained << shift);
    const uint64_t halfway = uint64_t{1} << (shift - 1);
    return retained + (remainder > halfway || (remainder == halfway && (retained & 1)));
}

TG_FDA_INLINE uint32_t pack_binary32(int64_t value, int unit_exponent) {
    if (value == 0) return 0;
    const uint32_t sign = value < 0 ? sign_bit : 0;
    const uint64_t magnitude = static_cast<uint64_t>(value < 0 ? -value : value);
    const int leading_bit = highest_bit(magnitude);
    int exponent = unit_exponent + leading_bit;
    if (exponent < -126) {
        const auto fraction = static_cast<uint32_t>(round_shift(magnitude, -149 - unit_exponent));
        return fraction ? sign | fraction : 0;
    }
    auto significand = static_cast<uint32_t>(round_shift(magnitude, leading_bit - 23));
    if (significand == (uint32_t{1} << 24)) {
        significand >>= 1;
        ++exponent;
    }
    if (exponent > 127) return sign | infinity;
    return sign | (static_cast<uint32_t>(exponent + 127) << 23) | (significand & fraction_mask);
}

TG_FDA_INLINE int64_t align(uint64_t magnitude, bool negative, int shift) {
    if (magnitude == 0 || shift <= -64) return 0;
    // Common exponent selection limits nonzero left shifts to frac_bits.
    const uint64_t aligned = shift >= 0 ? magnitude << shift : magnitude >> -shift;
    const auto signed_aligned = static_cast<int64_t>(aligned);
    return negative ? -signed_aligned : signed_aligned;
}

TG_FDA_INLINE uint32_t fda_group(
    const uint8_t* a, const uint8_t* b, int64_t b_stride, int lanes,
    uint32_t c, int frac_bits
) {
    if ((c & infinity) == infinity) return (c & fraction_mask) ? quiet_nan : c;
    const int biased = static_cast<int>((c >> 23) & 255);
    const uint64_t c_magnitude = (c & fraction_mask) | (biased ? (1u << 23) : 0u);
    const int c_exponent = biased ? biased - 150 : -149;
    int common = c_magnitude ? c_exponent + highest_bit(c_magnitude) : no_exponent;
    for (int i = 0; i < lanes; ++i) {
        const int product = half_units(a[i]) * half_units(b[i * b_stride]);
        if (product == 0) continue;
        const int leading = highest_bit(product < 0 ? -product : product) - 2;
        if (leading > common) common = leading;
    }
    if (common == no_exponent) return 0;

    const int unit_exponent = common - frac_bits;
    // At most 65 terms have magnitude below 2^(frac_bits+1). At 55 bits their
    // sum is below 2^63, and signed addition/negation never overflows.
    int64_t sum = align(c_magnitude, (c & sign_bit) != 0, c_exponent - unit_exponent);
    for (int i = 0; i < lanes; ++i) {
        const int product = half_units(a[i]) * half_units(b[i * b_stride]);
        sum += align(product < 0 ? -product : product, product < 0, -2 - unit_exponent);
    }
    return pack_binary32(sum, unit_exponent);
}

TG_FDA_INLINE uint32_t fda_element(
    const uint8_t* a, const uint8_t* b, int64_t b_stride, int64_t reduction,
    uint32_t c, int group_size, int frac_bits
) {
    for (int64_t start = 0; start < reduction;) {
        const int64_t remaining = reduction - start;
        const int lanes = remaining < group_size ? static_cast<int>(remaining) : group_size;
        // Absent tail lanes are zero products and never affect the max exponent.
        c = fda_group(a + start, b + start * b_stride, b_stride, lanes, c, frac_bits);
        start += lanes;
    }
    return c;
}

}  // namespace tensorgauge

#undef TG_FDA_INLINE
