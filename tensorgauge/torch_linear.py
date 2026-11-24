"""Forward-only PyTorch Linear replacement backed by grouped FP4 GEMM."""

import torch
from torch import nn

from . import cuda_fda
from .fp4 import _check_frac_bits, _check_group_size, float_to_bits, quantize_e2m1
from .gemm import _operation, gemm


def _check_tensor(
    tensor: torch.Tensor, name: str, dtype: torch.dtype, device: str = "cpu"
) -> None:
    if tensor.device.type != device or tensor.dtype != dtype or tensor.layout != torch.strided:
        raise ValueError(f"{name} must be a dense {device.upper()} {dtype} tensor")


class FP4Linear(nn.Module):
    """Snapshot a CPU float32 Linear with E2M1 weights and FP32 bias as initial C."""

    def __init__(
        self, linear: nn.Linear, *, group_size: int, frac_bits: int,
        architecture: str = "fda", backend: str = "cpu",
    ):
        super().__init__()
        _operation(architecture)
        _check_group_size(group_size)
        if backend == "cuda":
            if architecture != "fda":
                raise ValueError("CUDA supports FDA only")
            cuda_fda._check_frac_bits(frac_bits)
            cuda_fda._require_cuda()
        elif backend == "cpu":
            _check_frac_bits(frac_bits)
        else:
            raise ValueError("backend must be 'cpu' or 'cuda'")
        _check_tensor(linear.weight, "weight", torch.float32)
        if linear.in_features == 0 or linear.out_features == 0:
            raise ValueError("in_features and out_features must be positive")

        self.backend = backend
        self.architecture = architecture
        self.group_size = group_size
        self.frac_bits = frac_bits
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        weights = [[quantize_e2m1(value) for value in row] for row in linear.weight.detach().tolist()]
        self.register_buffer("encoded_weight", torch.tensor(weights, dtype=torch.uint8, device="cpu"))
        bias = linear.bias
        if bias is not None:
            _check_tensor(bias, "bias", torch.float32)
            bias = bias.detach().clone()
        self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_tensor(x, "input", torch.float32, self.backend)
        _check_tensor(self.encoded_weight, "encoded weight", torch.uint8, self.backend)
        if self.bias is not None:
            _check_tensor(self.bias, "bias", torch.float32, self.backend)
        if x.device != self.encoded_weight.device or (self.bias is not None and x.device != self.bias.device):
            raise ValueError("inputs, weights and bias must be on the same device")
        if self.backend == "cuda":
            if self.architecture != "fda":
                raise ValueError("CUDA supports FDA only")
            cuda_fda._check_frac_bits(self.frac_bits)
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(f"input must end in {self.in_features} features")
        if torch.is_grad_enabled() and x.requires_grad:
            raise ValueError("FP4Linear is forward-only and does not support input gradients")

        output_shape = (*x.shape[:-1], self.out_features)
        rows = x.reshape(-1, self.in_features)
        if rows.shape[0] == 0:
            return x.new_empty(output_shape)
        if self.backend == "cuda":
            encoded_a = cuda_fda._quantize_tensor(rows)
            encoded_b = self.encoded_weight.T.contiguous()
            c = None if self.bias is None else self.bias.expand(rows.shape[0], -1).contiguous()
            return cuda_fda._gemm_encoded(
                encoded_a, encoded_b, c, group_size=self.group_size, frac_bits=self.frac_bits,
            ).reshape(output_shape)

        encoded_a = [[quantize_e2m1(value) for value in row] for row in rows.tolist()]
        encoded_b = self.encoded_weight.T.tolist()
        c_bits = None if self.bias is None else [[float_to_bits(value) for value in self.bias.tolist()]] * len(rows)
        bits = gemm(
            encoded_a, encoded_b, c_bits,
            group_size=self.group_size, frac_bits=self.frac_bits, architecture=self.architecture,
        )
        # Reinterpret the raw binary32 bits instead of converting through host floats.
        return torch.tensor(bits, dtype=torch.uint32, device="cpu").view(torch.float32).reshape(output_shape)
