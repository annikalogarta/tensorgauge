"""32-element E2M1 blocks with independent UE8M0 operand scales."""

from collections.abc import Sequence
from dataclasses import dataclass
import math

from .fp4 import (
    Dyadic, _NAN, _check_bits, _check_frac_bits, _sum_aligned, _sum_dyadics, _terms,
    decode_e2m1, quantize_e2m1,
)


BLOCK_SIZE = 32
SCALE_BIAS = 127
NAN_SCALE = 255


@dataclass(frozen=True)
class MXFP4Block:
    codes: tuple[int, ...]
    scale: int

    def __post_init__(self) -> None:
        codes = tuple(self.codes)
        if len(codes) != BLOCK_SIZE:
            raise ValueError(f"MXFP4 blocks must contain {BLOCK_SIZE} codes")
        _check_bits(self.scale, 8, "UE8M0 scale")
        for code in codes:
            _check_bits(code, 4, "E2M1 value")
        object.__setattr__(self, "codes", codes)


def quantize_block(values: Sequence[float]) -> MXFP4Block:
    """Use the unadjusted MX scale and RNE E2M1, then zero-pad a short block."""
    if not 1 <= len(values) <= BLOCK_SIZE:
        raise ValueError(f"quantization needs 1..{BLOCK_SIZE} values")
    if any(not math.isfinite(value) for value in values):
        return MXFP4Block((0,) * BLOCK_SIZE, NAN_SCALE)

    amax = max(abs(value) for value in values)
    if amax == 0:
        exponent = 0
    else:
        # frexp's exponent is one above the leading exponent. E2M1 maxExp is 2.
        exponent = max(-SCALE_BIAS, min(SCALE_BIAS, math.frexp(amax)[1] - 3))
    codes = tuple(quantize_e2m1(math.ldexp(value, -exponent)) for value in values)
    return MXFP4Block(codes + (0,) * (BLOCK_SIZE - len(codes)), exponent + SCALE_BIAS)


def quantize_vector(values: Sequence[float]) -> tuple[MXFP4Block, ...]:
    """Quantize consecutive independent blocks along one reduction vector."""
    if not values:
        raise ValueError("MXFP4 reduction vectors must be nonempty")
    return tuple(quantize_block(values[start:start + BLOCK_SIZE])
                 for start in range(0, len(values), BLOCK_SIZE))


def decode_block(block: MXFP4Block) -> tuple[float, ...]:
    """Decode for host-side inspection. Arithmetic uses integer dyadics."""
    if block.scale == NAN_SCALE:
        return (math.nan,) * BLOCK_SIZE
    exponent = block.scale - SCALE_BIAS
    return tuple(math.ldexp(decode_e2m1(code), exponent) for code in block.codes)


def _scaled_terms(
    a: MXFP4Block, b: MXFP4Block, c_bits: int
) -> tuple[list[Dyadic], int | None]:
    if a.scale == NAN_SCALE or b.scale == NAN_SCALE:
        _check_bits(c_bits, 32, "C")
        return [], _NAN
    product_exponent = (a.scale - SCALE_BIAS) + (b.scale - SCALE_BIAS) - 2
    return _terms(a.codes, b.codes, c_bits, product_exponent=product_exponent)


def dot_add(a: MXFP4Block, b: MXFP4Block, c_bits: int = 0, *, frac_bits: int) -> int:
    """Align scaled products and FP32 C together, then round once to FP32."""
    _check_frac_bits(frac_bits)
    terms, exceptional = _scaled_terms(a, b, c_bits)
    return exceptional if exceptional is not None else _sum_aligned(terms, frac_bits)


def exact_dot_add(a: MXFP4Block, b: MXFP4Block, c_bits: int = 0) -> int:
    """Sum the scaled products and C exactly before one FP32 rounding."""
    terms, exceptional = _scaled_terms(a, b, c_bits)
    return exceptional if exceptional is not None else _sum_dyadics(terms)
