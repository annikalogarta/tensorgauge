#pragma once

#include "fda_bits.h"

__global__ void fda_gemm_kernel(
    const uint8_t* a, const uint8_t* b, const float* c, float* output,
    int64_t elements, int64_t columns, int64_t reduction, int group_size, int frac_bits
) {
    const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t index = first; index < elements; index += stride) {
        const int64_t row = index / columns;
        const int64_t column = index % columns;
        const uint32_t value = tensorgauge::fda_element(
            a + row * reduction, b + column, columns, reduction, __float_as_uint(c[index]),
            group_size, frac_bits);
        output[index] = __uint_as_float(value);
    }
}
