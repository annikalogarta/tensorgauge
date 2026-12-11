"""Forward-only PyTorch Linear replacement backed by low-precision grouped GEMM."""

import torch
from torch import nn

from . import bf16, cuda_fda, mxfp4
from .fp4 import _check_frac_bits, _check_group_size, float_to_bits, quantize_e2m1
from .gemm import _operation, bf16_gemm, gemm, mxfp4_gemm

_UNSCALED_QUANTIZERS = {"e2m1": quantize_e2m1, "bf16": bf16.quantize_bf16}


def _check_tensor(
    tensor: torch.Tensor, name: str, dtype: torch.dtype, device: str = "cpu"
) -> None:
    if tensor.device.type != device or tensor.dtype != dtype or tensor.layout != torch.strided:
        raise ValueError(f"{name} must be a dense {device.upper()} {dtype} tensor")


class FP4Linear(nn.Module):
    """Snapshot a CPU float32 Linear with E2M1, MXFP4, or BF16 operands and FP32 bias as initial C."""

    def __init__(
        self, linear: nn.Linear, *, group_size: int, frac_bits: int,
        architecture: str = "fda", backend: str = "cpu", operand_format: str = "e2m1",
    ):
        super().__init__()
        _operation(architecture)
        _check_group_size(group_size)
        if operand_format not in ("e2m1", "mxfp4", "bf16"):
            raise ValueError("operand_format must be 'e2m1', 'mxfp4', or 'bf16'")
        if operand_format == "mxfp4" and (
            backend != "cpu" or architecture != "fda" or group_size != mxfp4.BLOCK_SIZE
        ):
            raise ValueError("MXFP4 requires CPU FDA with group size 32")
        if operand_format == "bf16" and (backend != "cpu" or architecture != "fda"):
            raise ValueError("BF16 requires CPU FDA")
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

        self.operand_format = operand_format
        self.backend = backend
        self.architecture = architecture
        self.group_size = group_size
        self.frac_bits = frac_bits
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        weight_rows = linear.weight.detach().tolist()
        scales = None
        if operand_format == "mxfp4":
            blocks = [mxfp4.quantize_vector(row) for row in weight_rows]
            weights = [[block.codes for block in row] for row in blocks]
            scales = torch.tensor([[block.scale for block in row] for row in blocks],
                                  dtype=torch.uint8, device="cpu")
        else:
            quantize = _UNSCALED_QUANTIZERS[operand_format]
            weights = [[quantize(value) for value in row] for row in weight_rows]
        self.register_buffer("encoded_weight", torch.tensor(weights, dtype=self._code_dtype, device="cpu"))
        self.register_buffer("weight_scales", scales)
        bias = linear.bias
        if bias is not None:
            _check_tensor(bias, "bias", torch.float32)
            bias = bias.detach().clone()
        self.register_buffer("bias", bias)

    @property
    def _code_dtype(self) -> torch.dtype:
        return torch.int32 if self.operand_format == "bf16" else torch.uint8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_tensor(x, "input", torch.float32, self.backend)
        _check_tensor(self.encoded_weight, "encoded weight", self._code_dtype, self.backend)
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

        c_bits = None if self.bias is None else [[float_to_bits(value) for value in self.bias.tolist()]] * len(rows)
        if self.operand_format == "mxfp4":
            bits = self._mxfp4_bits(rows.tolist(), c_bits)
        else:
            quantize = _UNSCALED_QUANTIZERS[self.operand_format]
            encoded_a = [[quantize(value) for value in row] for row in rows.tolist()]
            encoded_b = self.encoded_weight.T.tolist()
            options = {"group_size": self.group_size, "frac_bits": self.frac_bits}
            if self.operand_format == "bf16":
                bits = bf16_gemm(encoded_a, encoded_b, c_bits, **options)
            else:
                bits = gemm(encoded_a, encoded_b, c_bits, architecture=self.architecture, **options)
        # Reinterpret the raw binary32 bits instead of converting through host floats.
        return torch.tensor(bits, dtype=torch.uint32, device="cpu").view(torch.float32).reshape(output_shape)

    def _mxfp4_bits(self, rows: list[list[float]], c_bits: list[list[int]] | None) -> list[list[int]]:
        a_rows = [mxfp4.quantize_vector(row) for row in rows]
        b_columns = [
            [mxfp4.MXFP4Block(tuple(codes), scale) for codes, scale in zip(column, scales)]
            for column, scales in zip(self.encoded_weight.tolist(), self.weight_scales.tolist())
        ]
        return mxfp4_gemm(a_rows, b_columns, c_bits, frac_bits=self.frac_bits)
