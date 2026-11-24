#include "../tensorgauge/csrc/fda_bits.h"

#ifdef _WIN32
#define TG_EXPORT __declspec(dllexport)
#else
#define TG_EXPORT
#endif

extern "C" TG_EXPORT void test_fda_gemm(
    const uint8_t* a, const uint8_t* b, const uint32_t* c, uint32_t* output,
    int64_t m, int64_t n, int64_t reduction, int group_size, int frac_bits
) {
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < n; ++col) {
            const int64_t dest = row * n + col;
            output[dest] = tensorgauge::fda_element(
                a + row * reduction, b + col, n, reduction, c[dest], group_size, frac_bits);
        }
    }
}

#undef TG_EXPORT
