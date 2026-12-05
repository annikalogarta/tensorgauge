import unittest

import torch
from torch import nn

from tensorgauge.fp4 import float_to_bits
from tensorgauge.gemm import mxfp4_gemm
from tensorgauge.mxfp4 import quantize_vector
from tensorgauge.torch_linear import FP4Linear


def spaced(first, second, tail):
    return [first] + [0.0] * 31 + [second] + [0.0] * 31 + [tail]


class MXFP4PipelineTest(unittest.TestCase):
    def test_rectangular_gemm_has_independent_row_column_scales_and_a_tail(self):
        a = [quantize_vector(spaced(1, 2, 4)), quantize_vector(spaced(-1, 0.5, -2))]
        b_columns = [quantize_vector(spaced(1, 3, 2)), quantize_vector(spaced(-2, 1, 0.5))]
        c = [[float_to_bits(0.25), float_to_bits(-0.5)],
             [float_to_bits(2.0), float_to_bits(-1.0)]]
        self.assertEqual(len(a[0]), 3)
        self.assertEqual(a[0][-1].codes[1:], (0,) * 31)
        self.assertNotEqual(a[0][0].scale, a[0][1].scale)
        expected = [[float_to_bits(15.25), float_to_bits(1.5)],
                    [float_to_bits(-1.5), float_to_bits(0.5)]]
        self.assertEqual(mxfp4_gemm(a, b_columns, c, frac_bits=24), expected)
        self.assertEqual(mxfp4_gemm(a, b_columns, c, frac_bits=None), expected)

    def test_exact_grouped_reference_preserves_fp32_feedback_boundaries(self):
        vector = quantize_vector([1.0] + [0.0] * 31 + [1.0])
        c = [[0x4B800000]]
        self.assertEqual(mxfp4_gemm([vector], [vector], c, frac_bits=160), c)
        self.assertEqual(mxfp4_gemm([vector], [vector], c, frac_bits=None), c)

    @torch.inference_mode()
    def test_linear_snapshots_weights_and_uses_three_block_scales(self):
        linear = nn.Linear(65, 2, dtype=torch.float32)
        linear.weight.copy_(torch.tensor([spaced(1, 3, 2), spaced(-2, 1, 0.5)]))
        linear.bias.copy_(torch.tensor([0.25, -0.5]))
        x = torch.tensor([spaced(1, 2, 4), spaced(-1, 0.5, -2)]).T.contiguous().T.unsqueeze(0)
        config = FP4Linear(linear, group_size=32, frac_bits=24, operand_format="mxfp4")
        self.assertEqual(config.weight_scales.shape, (2, 3))
        self.assertIn("weight_scales", config.state_dict())
        linear.weight.zero_()
        self.assertTrue(torch.equal(config(x), torch.tensor([[[15.25, 1.5], [-3.25, 1.0]]])))
        self.assertEqual(config(torch.empty((2, 0, 65))).shape, (2, 0, 2))

    def test_rejects_incompatible_blocks_and_execution_modes(self):
        one = quantize_vector([1.0])
        with self.assertRaises(ValueError):
            mxfp4_gemm([one], [one + one], frac_bits=7)
        with self.assertRaises(ValueError):
            mxfp4_gemm([one], [one], [[1 << 32]], frac_bits=7)
        with self.assertRaises(ValueError):
            mxfp4_gemm([one], [one], frac_bits=161)
        linear = nn.Linear(1, 1)
        for parameters in ({"group_size": 4}, {"architecture": "sda"}, {"backend": "cuda"}):
            with self.subTest(parameters=parameters):
                config = {"group_size": 32, "frac_bits": 7, "operand_format": "mxfp4"}
                config.update(parameters)
                with self.assertRaises(ValueError):
                    FP4Linear(linear, **config)
