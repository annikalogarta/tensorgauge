import csv
import math
import os
from pathlib import Path
import unittest

from tensorgauge import fp4, mxfp4


def block(scale, *codes):
    return mxfp4.MXFP4Block(tuple(codes) + (0,) * (32 - len(codes)), scale)


class MXFP4BlockTest(unittest.TestCase):
    def test_block_quantization_uses_one_scale_and_preserves_even_ties(self):
        encoded = mxfp4.quantize_block([8.0, 1.5, -6.0, -0.0])
        self.assertEqual(encoded, block(128, 6, 2, 13, 8))
        self.assertEqual(mxfp4.quantize_block([7.0]), block(127, 7))

    def test_zero_blocks_scale_limits_and_nonfinite_policy(self):
        self.assertEqual(mxfp4.quantize_block([-0.0, 0.0]), block(127, 8))
        self.assertEqual(mxfp4.quantize_block([math.ldexp(1.0, -150)]), block(0))
        for value in (math.inf, -math.inf, math.nan):
            self.assertEqual(mxfp4.quantize_block([1.0, value]), block(255))

    def test_invalid_encodings_and_lengths(self):
        for codes, scale in (((1,), 127), ((16,) * 32, 127), ((0,) * 32, 256)):
            with self.assertRaises(ValueError):
                mxfp4.MXFP4Block(codes, scale)
        for values in ([], [1.0] * 33):
            with self.assertRaises(ValueError):
                mxfp4.quantize_block(values)


class MXFP4DotAddTest(unittest.TestCase):
    def test_unity_scales_match_existing_fda(self):
        a, b = block(127, 7, 1, 15), block(127, 7, 1, 7)
        for width in (0, 3, 7, 24, 160):
            for c in (0, 1, 0xC2100000, 0x7F800000, 0xFFA12345):
                with self.subTest(width=width, c=c):
                    self.assertEqual(mxfp4.dot_add(a, b, c, frac_bits=width),
                                     fp4.dot_add(a.codes, b.codes, c, frac_bits=width))

    def test_both_scales_move_products_before_alignment_with_c(self):
        a, b = block(128, 7), block(125, 2)
        self.assertEqual(mxfp4.dot_add(a, b, 0x3F800000, frac_bits=7), 0x40800000)
        a, b = block(126, 3), block(126, 2)
        self.assertEqual(mxfp4.dot_add(a, b, 0x3F800000, frac_bits=1), 0x3F800000)
        self.assertEqual(mxfp4.dot_add(a, b, 0x3F800000, frac_bits=3), 0x3FB00000)

    def test_ties_subnormals_and_signed_overflow(self):
        b = block(51, 2)
        for a_code, expected in ((1, 0), (2, 1), (3, 2), (10, 0x80000001)):
            self.assertEqual(mxfp4.dot_add(block(54, a_code), b, frac_bits=7), expected)
        self.assertEqual(mxfp4.dot_add(block(254, 2), block(254, 2), frac_bits=0), 0x7F800000)
        self.assertEqual(mxfp4.dot_add(block(254, 10), block(254, 2), frac_bits=0), 0xFF800000)

    def test_huge_scaled_products_can_cancel_before_rounding(self):
        a, b = block(254, 2, 10), block(254, 2, 2)
        self.assertEqual(mxfp4.dot_add(a, b, 1, frac_bits=160), 0)
        self.assertEqual(mxfp4.exact_dot_add(a, b, 1), 1)

    def test_nan_scale_overrides_zero_codes_and_infinite_c(self):
        self.assertEqual(mxfp4.dot_add(block(255), block(127), 0x7F800000, frac_bits=0),
                         0x7FC00000)
        self.assertEqual(mxfp4.exact_dot_add(block(127), block(255)), 0x7FC00000)


class MXFP4ScalaVectorsTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("TENSORGAUGE_MXFP4_VECTORS"), "export MXFP4 Scala vectors")
    def test_scala_vectors_match_configured_and_exact_python_bits(self):
        fixture = Path(os.environ["TENSORGAUGE_MXFP4_VECTORS"])
        count = 0
        with fixture.open(newline="", encoding="ascii") as file:
            for row in csv.DictReader(file):
                def decode(name):
                    return mxfp4.MXFP4Block(tuple(int(code, 16) for code in row[name]),
                                            int(row[f"scale_{name}"]))

                a, b = decode("a"), decode("b")
                c, p = int(row["c_bits"], 16), int(row["frac_bits"])
                with self.subTest(case=row["case"], frac_bits=p):
                    self.assertEqual(mxfp4.dot_add(a, b, c, frac_bits=p), int(row["result_bits"], 16))
                    self.assertEqual(mxfp4.exact_dot_add(a, b, c), int(row["exact_bits"], 16))
                count += 1
        self.assertGreater(count, 0)
