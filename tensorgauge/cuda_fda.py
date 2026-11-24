"""CUDA FDA on encoded E2M1 matrices and binary32 accumulator tensors."""

from functools import cache
from pathlib import Path

import torch

from .fp4 import _MIDPOINTS, _check_group_size


MAX_FRAC_BITS = 55


def _check_frac_bits(frac_bits: int) -> None:
    if type(frac_bits) is not int or not 0 <= frac_bits <= MAX_FRAC_BITS:
        raise ValueError(f"CUDA FDA frac_bits must be an integer in 0..{MAX_FRAC_BITS}")


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA FDA requires a CUDA device and CUDA-enabled PyTorch")


@cache
def load_extension():
    """Build and load the CUDA extension on the first explicit request."""
    _require_cuda()
    from torch.utils.cpp_extension import CUDA_HOME, load

    if CUDA_HOME is None:
        raise RuntimeError("CUDA FDA requires a CUDA toolkit with nvcc and a compatible host compiler")
    directory = Path(__file__).with_name("csrc")
    return load(
        name="tensorgauge_cuda_fda",
        sources=[str(directory / name) for name in ("fda_bindings.cpp", "fda_cuda.cu")],
        extra_cuda_cflags=["-O2"],
        with_cuda=True,
    )


def _gemm_encoded(a, b, c, *, group_size: int, frac_bits: int) -> torch.Tensor:
    """Launch on already validated E2M1 codes."""
    _check_group_size(group_size)
    _check_frac_bits(frac_bits)
    if c is None:
        c = torch.zeros((a.shape[0], b.shape[1]), dtype=torch.float32, device=a.device)
    return load_extension().gemm(a, b, c, group_size, frac_bits)


def gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None = None,
    *,
    group_size: int,
    frac_bits: int,
) -> torch.Tensor:
    """Compute grouped FDA GEMM on CUDA with positive-sized contiguous matrices."""
    _check_group_size(group_size)
    _check_frac_bits(frac_bits)
    _require_cuda()
    if not a.is_cuda or a.device != b.device:
        raise ValueError("A and B must be on the same CUDA device")
    if a.ndim != 2 or b.ndim != 2 or a.numel() == 0 or b.numel() == 0:
        raise ValueError("A and B must be nonempty rank-2 matrices")
    if a.dtype != torch.uint8 or b.dtype != torch.uint8:
        raise ValueError("A and B must use uint8 E2M1 encodings")
    if int(torch.maximum(a.amax(), b.amax()).item()) > 15:
        raise ValueError("A and B entries must be E2M1 encodings in 0..15")
    if c is not None and torch.is_grad_enabled() and c.requires_grad:
        raise ValueError("CUDA FDA is forward-only and does not support C gradients")
    return _gemm_encoded(a, b, c, group_size=group_size, frac_bits=frac_bits)


def _quantize_tensor(values: torch.Tensor) -> torch.Tensor:
    """Apply the scalar E2M1 midpoint, even-tie and sign policy in PyTorch."""
    if not torch.isfinite(values).all().item():
        raise ValueError("E2M1 quantization requires finite values")
    midpoints = values.new_tensor(_MIDPOINTS)
    magnitudes = values.abs().contiguous()
    codes = torch.bucketize(magnitudes, midpoints)
    at_midpoint = magnitudes == midpoints[codes.clamp_max(len(_MIDPOINTS) - 1)]
    codes += (codes & 1) * at_midpoint
    sign = torch.signbit(values).to(torch.int64) << 3
    return (codes | sign).to(torch.uint8).contiguous()
