#include "../tensorgauge/csrc/fda_bits.h"

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    int64_t m, n, reduction;
    int group_size, frac_bits;
    while (std::cin >> m >> n >> reduction >> group_size >> frac_bits) {
        std::vector<uint8_t> a(m * reduction), b(reduction * n);
        std::vector<uint32_t> c(m * n);
        unsigned value;
        for (auto& code : a) {
            if (!(std::cin >> value) || value > 15) return 1;
            code = static_cast<uint8_t>(value);
        }
        for (auto& code : b) {
            if (!(std::cin >> value) || value > 15) return 1;
            code = static_cast<uint8_t>(value);
        }
        for (auto& bits : c) {
            if (!(std::cin >> bits)) return 1;
        }
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                std::cout << tensorgauge::fda_element(
                    a.data() + row * reduction, b.data() + col, n, reduction,
                    c[row * n + col], group_size, frac_bits) << '\n';
            }
        }
    }
    return std::cin.eof() ? 0 : 1;
}
