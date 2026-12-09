import unittest

import torch
from torch import nn

from tensorgauge.bf16 import exact_dot_add
from tensorgauge.fp4 import float_to_bits
from tensorgauge.gemm import bf16_gemm
from tensorgauge.torch_linear import FP4Linear


class BF16GemmTest(unittest.TestCase):
    def test_rectangular_gemm_repeats_the_fda_and_pads_the_tail(self):
        a = [[0x3F80, 0x4000, 0xBF80, 0x3F00, 0xC000], [0, 0x3FC0, 0, 0x4000, 0]]
        b = [[0x3F80, 0], [0x3F80, 0x3F80], [0x4000, 0], [0, 0xBF80], [0x3FC0, 0x3F80]]
        c = [[float_to_bits(0.5), float_to_bits(-2.0)], [0, float_to_bits(1.0)]]
        expected = [[float_to_bits(x) for x in row] for row in [[-1.5, -2.5], [1.5, 0.5]]]
        for frac_bits in (24, None):
            self.assertEqual(bf16_gemm(a, b, c, group_size=2, frac_bits=frac_bits), expected)

    def test_each_group_rounds_its_accumulator(self):
        a, b = [[0x3F80, 0x3F80]], [[0x3F80], [0x3F80]]
        c = float_to_bits(2**24)
        for frac_bits in (24, None):
            self.assertEqual(bf16_gemm(a, b, [[c]], group_size=1, frac_bits=frac_bits), [[c]])
        self.assertEqual(exact_dot_add(a[0], [0x3F80, 0x3F80], c), c + 1)

    def test_special_values_and_input_validation(self):
        self.assertEqual(bf16_gemm([[0x7F80, 0xFF80]], [[0x3F80], [0x3F80]],
                                   group_size=1, frac_bits=0), [[0x7FC00000]])
        self.assertEqual(bf16_gemm([[0xBF80]], [[0x7F80]], group_size=4, frac_bits=None),
                         [[0xFF800000]])
        for a, b, c, group, width in (
            ([[0x10000]], [[0]], None, 1, 0),
            ([[0], [0, 0]], [[0]], None, 1, 0),
            ([[0, 0]], [[0]], None, 1, 0),
            ([[0]], [[0]], [[0, 0]], 1, 0),
            ([[0]], [[0]], None, 65, 0),
            ([[0]], [[0]], None, 1, -1),
        ):
            with self.subTest(a=a, b=b, c=c, group=group, width=width), self.assertRaises(ValueError):
                bf16_gemm(a, b, c, group_size=group, frac_bits=width)


class BF16LinearTest(unittest.TestCase):
    def test_weight_and_input_round_to_bf16_and_bias_stays_fp32(self):
        linear = nn.Linear(2, 1)
        with torch.no_grad():
            linear.weight.copy_(torch.tensor([[1 + 3 / 256, -1.0]]))
            linear.bias.fill_(1 / 1024)
        layer = FP4Linear(linear, group_size=2, frac_bits=24, operand_format="bf16")
        self.assertEqual(layer.encoded_weight.tolist(), [[0x3F82, 0xBF80]])
        self.assertEqual(layer.bias.item(), 1 / 1024)
        with torch.no_grad():
            linear.weight.zero_()
            linear.bias.zero_()

        row = torch.tensor([1 + 1 / 256, 1.0])
        self.assertEqual(layer(row).item(), 17 / 1024)
        batch = row.expand(2, 3, 2).transpose(0, 1)
        self.assertTrue(torch.equal(layer(batch), torch.full((3, 2, 1), 17 / 1024)))
        self.assertEqual(layer(torch.empty(0, 2)).shape, (0, 1))

    def test_precision_is_used_and_unsupported_backends_are_rejected(self):
        linear = nn.Linear(1, 1)
        with torch.no_grad():
            linear.weight.fill_(1.5)
            linear.bias.fill_(-1.0)
        x = torch.ones(1)
        for width, value in ((0, 0.0), (1, 0.5)):
            layer = FP4Linear(linear, group_size=4, frac_bits=width, operand_format="bf16")
            self.assertEqual(layer(x).item(), value)
        for options in ({"architecture": "sda"}, {"backend": "cuda"}):
            with self.assertRaisesRegex(ValueError, "BF16 requires CPU FDA"):
                FP4Linear(linear, group_size=4, frac_bits=1, operand_format="bf16", **options)


if __name__ == "__main__":
    unittest.main()
