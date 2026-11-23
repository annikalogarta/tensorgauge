import unittest

import torch
from torch import nn

from tensorgauge.torch_linear import FP4Linear


class FP4LinearTest(unittest.TestCase):
    @torch.no_grad()
    def test_bias_is_c_and_intermediate_precision_changes_forward_output(self):
        linear = nn.Linear(3, 1, device="cpu", dtype=torch.float32)
        linear.weight.copy_(torch.tensor([[6.0, 0.5, 0.0]]))
        linear.bias.fill_(-36.0)
        x = torch.tensor([[6.0, 0.5, 0.0]])
        low = FP4Linear(linear, group_size=2, frac_bits=0)
        high = FP4Linear(linear, group_size=2, frac_bits=7)
        self.assertTrue(torch.equal(low(x), torch.tensor([[0.0]])))
        self.assertTrue(torch.equal(high(x), torch.tensor([[0.25]])))
        self.assertTrue(torch.equal(high(x), linear(x)))

    @torch.no_grad()
    def test_quantized_weight_and_input_with_noncontiguous_batch_and_no_bias(self):
        linear = nn.Linear(3, 2, bias=False, device="cpu", dtype=torch.float32)
        linear.weight.copy_(torch.tensor([[0.75, -2.5, 6.5], [0.25, 0.75, -1.25]]))
        x = torch.tensor([[0.25, -0.8], [0.8, 0.26], [-8.0, 1.25]]).T.unsqueeze(0)
        self.assertFalse(x.is_contiguous())
        wrapped = FP4Linear(linear, group_size=2, frac_bits=24)
        result = wrapped(x)
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual(result.device.type, "cpu")
        self.assertTrue(torch.equal(result, torch.tensor([[[-38.0, 7.0], [4.0, -0.5]]])))

    @torch.no_grad()
    def test_weights_and_bias_are_snapshotted_and_vector_and_empty_batch_work(self):
        linear = nn.Linear(2, 1, device="cpu", dtype=torch.float32)
        linear.weight.fill_(1.0)
        linear.bias.fill_(0.5)
        wrapped = FP4Linear(linear, group_size=4, frac_bits=7)
        linear.weight.zero_()
        linear.bias.zero_()
        self.assertTrue(torch.equal(wrapped(torch.tensor([1.5, 2.0])), torch.tensor([4.0])))
        self.assertEqual(wrapped(torch.empty(2, 0, 2)).shape, (2, 0, 1))

    def test_unsupported_inputs_raise_and_inference_mode_works(self):
        linear = nn.Linear(2, 1, device="cpu", dtype=torch.float32)
        wrapped = FP4Linear(linear, group_size=2, frac_bits=7)
        for x in (torch.ones(2, dtype=torch.float64), torch.ones(3),
                  torch.tensor([float("inf"), 1.0])):
            with self.assertRaises(ValueError):
                wrapped(x)
        x = torch.ones(2, requires_grad=True)
        with self.assertRaises(ValueError):
            wrapped(x)
        with torch.inference_mode():
            self.assertFalse(wrapped(x).requires_grad)
        with self.assertRaises(ValueError):
            FP4Linear(linear, group_size=0, frac_bits=7)
