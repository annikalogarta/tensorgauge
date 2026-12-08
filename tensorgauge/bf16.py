"""BF16-input fused dot-add with a binary32 accumulator and result."""

from collections.abc import Sequence

from .fp4 import (
    Dyadic, _INFINITY, _NAN, _SIGN, _check_bits, _check_frac_bits, _check_group_size,
    _decode_c, _exceptional_c, _sum_aligned, _sum_dyadics, bits_to_float, float_to_bits,
)


_BF16_INFINITY = 0x7F80


def from_float32_bits(bits: int) -> int:
    """Convert a binary32 encoding to BF16, nearest-even with canonical NaN."""
    _check_bits(bits, 32, "binary32 value")
    if (bits & 0x7FFFFFFF) > _INFINITY:
        return 0x7FC0
    upper = bits >> 16
    return (bits + 0x7FFF + (upper & 1)) >> 16


def quantize_bf16(value: float) -> int:
    """Encode a binary32-valued host float as BF16."""
    return from_float32_bits(float_to_bits(value))


def decode_bf16(bits: int) -> float:
    """Decode a BF16 encoding for host-side inspection."""
    _check_bits(bits, 16, "BF16 value")
    return bits_to_float(bits << 16)


def _decode_finite(bits: int) -> Dyadic:
    exponent = (bits >> 7) & 255
    magnitude = (bits & 127) | (128 if exponent else 0)
    return (-magnitude if bits & 0x8000 else magnitude), max(1, exponent) - 134


def _terms(a: Sequence[int], b: Sequence[int], c_bits: int) -> tuple[list[Dyadic], int | None]:
    _check_group_size(len(a))
    if len(a) != len(b):
        raise ValueError("dot-add operand lengths must match")
    _check_bits(c_bits, 32, "C")

    exceptional = _exceptional_c(c_bits)
    invalid = exceptional == _NAN
    infinities = set() if exceptional is None or invalid else {exceptional}
    terms = []
    if exceptional is None:
        c = _decode_c(c_bits)
        if c[0]:
            terms.append(c)

    for x, y in zip(a, b):
        _check_bits(x, 16, "BF16 value")
        _check_bits(y, 16, "BF16 value")
        x_abs, y_abs = x & 0x7FFF, y & 0x7FFF
        if x_abs > _BF16_INFINITY or y_abs > _BF16_INFINITY:
            invalid = True
        elif x_abs == _BF16_INFINITY or y_abs == _BF16_INFINITY:
            if x_abs == 0 or y_abs == 0:
                invalid = True
            else:
                infinities.add(_INFINITY | (_SIGN if (x ^ y) & 0x8000 else 0))
        elif x_abs and y_abs:
            x_coeff, x_exp = _decode_finite(x)
            y_coeff, y_exp = _decode_finite(y)
            terms.append((x_coeff * y_coeff, x_exp + y_exp))

    if invalid or len(infinities) > 1:
        return [], _NAN
    return ([], next(iter(infinities))) if infinities else (terms, None)


def dot_add(a: Sequence[int], b: Sequence[int], c_bits: int = 0, *, frac_bits: int) -> int:
    """Align exact BF16 products and C, truncate magnitudes, then round once to FP32."""
    _check_frac_bits(frac_bits)
    terms, exceptional = _terms(a, b, c_bits)
    return exceptional if exceptional is not None else _sum_aligned(terms, frac_bits)


def exact_dot_add(a: Sequence[int], b: Sequence[int], c_bits: int = 0) -> int:
    """Sum the same terms without alignment truncation, then round once to FP32."""
    terms, exceptional = _terms(a, b, c_bits)
    return exceptional if exceptional is not None else _sum_dyadics(terms)
