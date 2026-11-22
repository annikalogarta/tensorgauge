import unittest

from tensorgauge.fp4 import float_to_bits
from tensorgauge.gemm import gemm


class GroupedGemmTest(unittest.TestCase):
    def test_rectangular_gemm_distinct_c_and_tail(self):
        a = [[2, 4, 9], [11, 0, 2]]
        b = [[4, 2], [1, 10], [6, 3]]
        c = [[float_to_bits(0.5), float_to_bits(-1.0)],
             [float_to_bits(2.0), float_to_bits(-0.5)]]
        self.assertEqual(
            gemm(a, b, c, group_size=2, frac_bits=24),
            [[0x3FC00000, 0xC0300000], [0x40400000, 0xBF000000]],
        )

    def test_groups_round_to_binary32_before_feeding_next_c(self):
        a = [[2, 2, 0]]
        b = [[2], [2], [0]]
        c = [[0x4B800000]]
        self.assertEqual(gemm(a, b, c, group_size=1, frac_bits=160), [[0x4B800000]])
        self.assertEqual(gemm(a, b, c, group_size=2, frac_bits=160), [[0x4B800001]])

    def test_natural_order_and_group_size_change_swamping(self):
        swamped = [[7, 1, 15]]
        swamped_b = [[7], [1], [7]]
        preserved = [[7, 15, 1]]
        preserved_b = [[7], [7], [1]]
        self.assertEqual(gemm(swamped, swamped_b, group_size=2, frac_bits=0), [[0]])
        self.assertEqual(gemm(preserved, preserved_b, group_size=2, frac_bits=0), [[0x3E800000]])
        self.assertEqual(gemm(preserved, preserved_b, group_size=3, frac_bits=0), [[0]])
        self.assertEqual(gemm(swamped, swamped_b, group_size=2, frac_bits=7), [[0x3E800000]])

    def test_full_reduction_dimension_can_exceed_maximum_hardware_group(self):
        self.assertEqual(gemm([[2] * 65], [[2]] * 65, group_size=64, frac_bits=7),
                         [[0x42820000]])

    def test_preserves_special_accumulator_policy_between_groups(self):
        a = [[2, 2]]
        b = [[2, 2], [2, 2]]
        self.assertEqual(
            gemm(a, b, [[0xFFA12345, 0xFF800000]], group_size=1, frac_bits=0),
            [[0x7FC00000, 0xFF800000]],
        )

    def test_rejects_bad_shape_codes_and_configuration(self):
        bad_calls = (
            ([], [[1]], None, 1, 0),
            ([[1], [1, 2]], [[1]], None, 1, 0),
            ([[1]], [[]], None, 1, 0),
            ([[1, 2]], [[1]], None, 1, 0),
            ([[1]], [[1]], [[0, 0]], 1, 0),
            ([[1]], [[1]], [[0x100000000]], 1, 0),
            ([[16]], [[1]], None, 1, 0),
            ([[1]], [[1]], None, 0, 0),
            ([[1]], [[1]], None, 65, 0),
            ([[1]], [[1]], None, 1, 161),
        )
        for a, b, c, group_size, frac_bits in bad_calls:
            with self.subTest(a=a, b=b, c=c, group_size=group_size, frac_bits=frac_bits):
                with self.assertRaises(ValueError):
                    gemm(a, b, c, group_size=group_size, frac_bits=frac_bits)
