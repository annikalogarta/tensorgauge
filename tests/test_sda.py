import random
import unittest

import torch
from torch import nn

from tensorgauge.fp4 import dot_add, separated_dot_add
from tensorgauge.gemm import gemm
from tensorgauge.torch_linear import FP4Linear


class SeparatedDotAddTest(unittest.TestCase):
    def test_c_is_added_after_reducing_positive_and_negative_products(self):
        a, b, c = [4, 11], [3, 2], 0x3E800000  # 3 - 1.5 + 0.25
        self.assertEqual(separated_dot_add(a, b, c, frac_bits=0), 0x40100000)
        self.assertEqual(separated_dot_add(a, b, c, frac_bits=2), 0x3FE00000)

    def test_c_changes_which_design_is_closer_to_exact(self):
        # FDA loses two small products. SDA retains them.
        self.assertEqual(dot_add([2, 2], [2, 2], 0x40800000, frac_bits=0), 0x40800000)
        self.assertEqual(separated_dot_add([2, 2], [2, 2], 0x40800000, frac_bits=0), 0x40C00000)
        # FDA's truncated terms still cancel. SDA rounds the product before cancellation.
        self.assertEqual(dot_add([3], [2], 0xBFC00000, frac_bits=0), 0)
        self.assertEqual(separated_dot_add([3], [2], 0xBFC00000, frac_bits=0), 0xBF000000)

    def test_final_add_rounds_ties_up_or_down_independently_of_frac_bits(self):
        self.assertEqual(separated_dot_add([2], [2], 0x4B800000, frac_bits=0), 0x4B800000)
        self.assertEqual(separated_dot_add([2], [2], 0x4B800001, frac_bits=0), 0x4B800002)
        self.assertEqual(separated_dot_add([10], [2], 0x4B800000, frac_bits=0), 0x4B7FFFFF)

    def test_cancellation_preserves_subnormal_and_canonicalizes_zeros_and_nan(self):
        a, b = [7, 15], [7, 7]
        for acc, expected in ((1, 1), (0x80000001, 0x80000001), (0x80000000, 0),
                              (0x7F800000, 0x7F800000), (0xFF800000, 0xFF800000),
                              (0xFFA12345, 0x7FC00000)):
            with self.subTest(acc=hex(acc)):
                self.assertEqual(separated_dot_add(a, b, acc, frac_bits=0), expected)

    def test_seven_bits_retain_all_products_even_with_full_range_c(self):
        rng = random.Random(20261130)
        for group_size in (1, 2, 4, 8, 64):
            for case in range(40):
                a, b = ([rng.randrange(16) for _ in range(group_size)] for _ in range(2))
                acc = rng.getrandbits(32)
                with self.subTest(group_size=group_size, case=case, acc=hex(acc)):
                    self.assertEqual(
                        separated_dot_add(a, b, acc, frac_bits=7),
                        dot_add(a, b, acc, frac_bits=160),
                    )

    def test_invalid_width_c_and_encoding_are_rejected(self):
        for a, c, width in (([1], -1, 0), ([16], 0, 0), ([1], 0, 161)):
            with self.assertRaises(ValueError):
                separated_dot_add(a, [1], c, frac_bits=width)


class SeparatedPipelineTest(unittest.TestCase):
    def test_gemm_feedback_and_zero_padded_tail(self):
        a, b, c = [[3, 3, 3]], [[2], [2], [2]], [[0xBFC00000]]
        self.assertEqual(gemm(a, b, c, group_size=2, frac_bits=0), [[0x40000000]])
        self.assertEqual(
            gemm(a, b, c, group_size=2, frac_bits=0, architecture="sda"),
            [[0x3FC00000]],
        )

    @torch.inference_mode()
    def test_linear_uses_same_input_weights_and_bias_for_both_architectures(self):
        linear = nn.Linear(3, 1)
        linear.weight.fill_(1)
        linear.bias.fill_(-1.5)
        x = torch.full((2, 3), 1.6)  # E2M1 encodes 1.5
        fda = FP4Linear(linear, group_size=2, frac_bits=0)
        sda = FP4Linear(linear, group_size=2, frac_bits=0, architecture="sda")
        self.assertTrue(torch.equal(fda.encoded_weight, sda.encoded_weight))
        self.assertTrue(torch.equal(fda(x), torch.full((2, 1), 2.0)))
        self.assertTrue(torch.equal(sda(x), torch.full((2, 1), 1.5)))

    def test_unknown_architecture_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "architecture"):
            gemm([[2]], [[2]], group_size=1, frac_bits=0, architecture="other")
        with self.assertRaisesRegex(ValueError, "architecture"):
            FP4Linear(nn.Linear(1, 1), group_size=1, frac_bits=0, architecture="other")
