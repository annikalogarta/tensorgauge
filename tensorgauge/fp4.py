"""Unscaled E2M1 dot-add operations with raw binary32 C and result."""

from bisect import bisect_left
from collections.abc import Sequence
import math
import struct


MAX_GROUP_SIZE = 64
MAX_FRAC_BITS = 160
_HALF_UNITS = (0, 1, 2, 3, 4, 6, 8, 12)
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_SIGN = 0x80000000
_INFINITY = 0x7F800000
_FRACTION = 0x007FFFFF
_NAN = 0x7FC00000

# A dyadic term is (signed coefficient, exponent) representing coefficient * 2**exponent.
Dyadic = tuple[int, int]


def _check_bits(value: int, width: int, name: str) -> None:
    if type(value) is not int or not 0 <= value < 1 << width:
        raise ValueError(f"{name} must be an unsigned {width}-bit encoding")


def _check_frac_bits(frac_bits: int) -> None:
    if type(frac_bits) is not int or not 0 <= frac_bits <= MAX_FRAC_BITS:
        raise ValueError(f"frac_bits must be an integer in 0..{MAX_FRAC_BITS}")


def _check_group_size(size: int) -> None:
    if type(size) is not int or not 1 <= size <= MAX_GROUP_SIZE:
        raise ValueError(f"group size must be an integer in 1..{MAX_GROUP_SIZE}")


def bits_to_float(bits: int) -> float:
    """Decode a raw binary32 encoding for host-side inspection."""
    _check_bits(bits, 32, "binary32 value")
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def float_to_bits(value: float) -> int:
    """Encode a host float as binary32, for example to seed C."""
    return struct.unpack(">I", struct.pack(">f", value))[0]


def _half_units(bits: int) -> int:
    _check_bits(bits, 4, "E2M1 value")
    magnitude = _HALF_UNITS[bits & 7]
    return -magnitude if bits & 8 else magnitude


def decode_e2m1(bits: int) -> float:
    """Decode E2M1, preserving the sign of zero."""
    half_units = _half_units(bits)
    return -0.0 if bits == 8 else half_units / 2


def quantize_e2m1(value: float) -> int:
    """Round a finite host value to E2M1, with even ties and saturation."""
    if not math.isfinite(value):
        raise ValueError("E2M1 quantization requires a finite value")
    magnitude = abs(value)
    code = bisect_left(_MIDPOINTS, magnitude)
    if code < len(_MIDPOINTS) and code % 2 and magnitude == _MIDPOINTS[code]:
        code += 1
    return code | (8 if math.copysign(1.0, value) < 0 else 0)


def _decode_c(bits: int) -> Dyadic:
    biased_exponent = (bits >> 23) & 255
    fraction = bits & _FRACTION
    magnitude = fraction | (1 << 23 if biased_exponent else 0)
    coefficient = -magnitude if bits & _SIGN else magnitude
    return coefficient, biased_exponent - 150 if biased_exponent else -149


def _exceptional_c(bits: int) -> int | None:
    if (bits & _INFINITY) == _INFINITY:
        return _NAN if bits & _FRACTION else bits
    return None


def _terms(
    a: Sequence[int], b: Sequence[int], c_bits: int, *, product_exponent: int = -2
) -> tuple[list[Dyadic], int | None]:
    _check_group_size(len(a))
    if len(a) != len(b):
        raise ValueError("dot-add operand lengths must match")
    _check_bits(c_bits, 32, "C")
    terms = [(_half_units(x) * _half_units(y), product_exponent) for x, y in zip(a, b)]
    exceptional = _exceptional_c(c_bits)
    if exceptional is not None:
        return [], exceptional
    terms.append(_decode_c(c_bits))
    return [(coefficient, exponent) for coefficient, exponent in terms if coefficient], None


def _round_integer(magnitude: int, shift: int) -> int:
    if shift <= 0:
        return magnitude << -shift
    quotient = magnitude >> shift
    remainder = magnitude - (quotient << shift)
    halfway = 1 << (shift - 1)
    return quotient + int(remainder > halfway or (remainder == halfway and quotient % 2 == 1))


def _round_binary32(coefficient: int, base_exponent: int) -> int:
    """Round a dyadic once to binary32 using only integer operations."""
    if coefficient == 0:
        return 0
    magnitude = abs(coefficient)
    sign = _SIGN if coefficient < 0 else 0
    width = magnitude.bit_length()
    exponent = base_exponent + width - 1
    if exponent < -126:
        fraction = _round_integer(magnitude, -149 - base_exponent)
        # A carry into bit 23 encodes the smallest normal.
        return sign | fraction if fraction else 0
    significand = _round_integer(magnitude, width - 24)
    if significand == 1 << 24:
        significand >>= 1
        exponent += 1
    if exponent > 127:
        return sign | _INFINITY
    return sign | ((exponent + 127) << 23) | (significand & _FRACTION)


def dot_add(a: Sequence[int], b: Sequence[int], c_bits: int = 0, *, frac_bits: int) -> int:
    """Run one FP4DotAdd group and return raw binary32 output bits."""
    _check_frac_bits(frac_bits)
    terms, exceptional = _terms(a, b, c_bits)
    if exceptional is not None:
        return exceptional
    return _sum_aligned(terms, frac_bits)


def _sum_aligned(terms: Sequence[Dyadic], frac_bits: int) -> int:
    if not terms:
        return 0

    common = max(exponent + abs(coefficient).bit_length() - 1 for coefficient, exponent in terms)
    unit_exponent = common - frac_bits
    retained = 0
    for coefficient, exponent in terms:
        shift = exponent - unit_exponent
        magnitude = abs(coefficient)
        aligned = magnitude << shift if shift >= 0 else magnitude >> -shift
        retained += -aligned if coefficient < 0 else aligned
    return _round_binary32(retained, unit_exponent)


def exact_dot_add(a: Sequence[int], b: Sequence[int], c_bits: int = 0) -> int:
    """Sum the same terms exactly, then round once to binary32."""
    terms, exceptional = _terms(a, b, c_bits)
    if exceptional is not None:
        return exceptional
    return _sum_dyadics(terms)


def _sum_dyadics(terms: Sequence[Dyadic]) -> int:
    if not terms:
        return 0
    unit_exponent = min(exponent for _, exponent in terms)
    result = sum(coefficient << (exponent - unit_exponent) for coefficient, exponent in terms)
    return _round_binary32(result, unit_exponent)


def separated_dot_add(a: Sequence[int], b: Sequence[int], c_bits: int = 0, *, frac_bits: int) -> int:
    """Round a product-only reduction to binary32, then add C with binary32 RNE."""
    _check_bits(c_bits, 32, "C")
    dot_bits = dot_add(a, b, frac_bits=frac_bits)
    exceptional = _exceptional_c(c_bits)
    if exceptional is not None:
        return exceptional
    return _sum_dyadics((_decode_c(dot_bits), _decode_c(c_bits)))
