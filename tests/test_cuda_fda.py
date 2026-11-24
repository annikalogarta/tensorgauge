import csv
import os
from pathlib import Path
import random
import subprocess
import unittest
from unittest.mock import patch

import torch
from torch import nn

from tensorgauge import cuda_fda
from tensorgauge.gemm import gemm
from tensorgauge.torch_linear import FP4Linear


def cases(widths):
    """Replay Scala FDA vectors, then exercise seeded rectangular and tail GEMMs."""
    widths = tuple(widths)
    fixture = Path(__file__).with_name("fp4_dot_add_vectors.csv")
    with fixture.open(newline="", encoding="ascii") as file:
        for row in csv.DictReader(file):
            p = int(row["frac_bits"])
            if p > 55:
                continue
            a = [int(code, 16) for code in row["a"]]
            b = [[int(code, 16)] for code in row["b"]]
            yield [a], b, [[int(row["c_bits"], 16)]], len(a), p

    rng = random.Random(20261130)
    for m, n, reduction, group_size in ((2, 3, 1, 1), (1, 2, 7, 2), (5, 7, 13, 4),
                                        (2, 4, 19, 8), (3, 2, 65, 64)):
        for p in widths:
            a = [[rng.randrange(16) for _ in range(reduction)] for _ in range(m)]
            b = [[rng.randrange(16) for _ in range(n)] for _ in range(reduction)]
            c = [[rng.getrandbits(32) for _ in range(n)] for _ in range(m)]
            yield a, b, c, group_size, p

    yield [[7, 1, 15]], [[7], [1], [7]], [[0]], 2, 0
    yield [[7, 15, 0]], [[7], [7], [0]], [[1]], 2, 55
    yield [[2, 2, 0]], [[2], [2], [0]], [[0x4B800000]], 1, 55
    yield [[7] * 64], [[7]] * 64, [[0x42100000]], 64, 55
    yield [[8, 0]], [[0, 0, 0, 0], [8, 8, 8, 8]], [
        [0x80000000, 0x80000001, 0x7F800000, 0xFFA12345]
    ], 1, 55


def device_bits(tensor):
    return (tensor.view(torch.int32).cpu().to(torch.int64) & 0xFFFFFFFF).tolist()


class CudaBackendTest(unittest.TestCase):
    def test_explicit_cuda_requests_never_fall_back_to_cpu(self):
        a = torch.zeros((1, 1), dtype=torch.uint8)
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                cuda_fda.gemm(a, a, group_size=1, frac_bits=7)
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                FP4Linear(nn.Linear(1, 1), group_size=1, frac_bits=7, backend="cuda")

    def test_unsupported_precision_and_architecture_fail_explicitly(self):
        a = torch.zeros((1, 1), dtype=torch.uint8)
        for width in (-1, 56, 160):
            with self.assertRaisesRegex(ValueError, "0..55"):
                cuda_fda.gemm(a, a, group_size=1, frac_bits=width)
        with self.assertRaisesRegex(ValueError, "FDA"):
            FP4Linear(nn.Linear(1, 1), group_size=1, frac_bits=7, architecture="sda", backend="cuda")
        with self.assertRaisesRegex(ValueError, "backend"):
            FP4Linear(nn.Linear(1, 1), group_size=1, frac_bits=7, backend="other")


@unittest.skipUnless(os.environ.get("TENSORGAUGE_HOST_FDA_EXE"), "set TENSORGAUGE_HOST_FDA_EXE to run native arithmetic")
class NativeFdaTest(unittest.TestCase):
    def test_shared_native_arithmetic_matches_python_at_every_supported_width(self):
        payload, expected = [], []
        for a, b, c, k, p in cases(range(56)):
            payload.extend((len(a), len(b[0]), len(b), k, p))
            for matrix in (a, b, c):
                payload.extend(value for row in matrix for value in row)
            result = gemm(a, b, c, group_size=k, frac_bits=p)
            expected.extend(value for row in result for value in row)
        output = subprocess.run(
            [os.environ["TENSORGAUGE_HOST_FDA_EXE"]],
            input=" ".join(map(str, payload)), capture_output=True, text=True, check=True,
        ).stdout
        self.assertEqual([int(value) for value in output.split()], expected)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA device and CUDA-enabled PyTorch are required")
class CudaDeviceTest(unittest.TestCase):
    @torch.inference_mode()
    def test_gemm_matches_python_on_nondefault_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for a, b, c, k, p in cases((0, 1, 7, 23, 24, 55)):
                left = torch.tensor(a, dtype=torch.uint8, device="cuda")
                right = torch.tensor(b, dtype=torch.uint8, device="cuda")
                bias = torch.tensor(c, dtype=torch.uint32).view(torch.float32).cuda()
                output = cuda_fda.gemm(left, right, bias, group_size=k, frac_bits=p)
                self.assertEqual(device_bits(output), gemm(a, b, c, group_size=k, frac_bits=p))

    @torch.inference_mode()
    def test_quantized_linear_matches_cpu_bitwise(self):
        linear = nn.Linear(5, 2)
        linear.weight.copy_(torch.tensor([[1.5, -0.75, 6.0, -0.5, 0.25],
                                          [-1.25, 2.5, -6.0, 1.0, 0.5]]))
        linear.bias.copy_(torch.tensor([2.25, -0.125]))
        x = torch.tensor([[0.25, 0.75, -6.25, -0.0, 1.25],
                          [-0.251, -1.75, 2.5, 3.5, -5.0]])
        for p in (0, 4, 7, 24, 55):
            cpu = FP4Linear(linear, group_size=2, frac_bits=p)
            gpu = FP4Linear(linear, group_size=2, frac_bits=p, backend="cuda").cuda()
            self.assertEqual(device_bits(gpu(x.cuda())), device_bits(cpu(x)))
