import csv
import os
import unittest

from tensorgauge import bf16, fp4


class BF16ConversionTest(unittest.TestCase):
    def test_round_to_nearest_even_and_carry_between_fp32_and_bf16(self):
        cases = {
            0x3F807FFF: 0x3F80, 0x3F808000: 0x3F80, 0x3F808001: 0x3F81,
            0x3F818000: 0x3F82, 0xBF808000: 0xBF80, 0x3FFF8000: 0x4000,
            0x00008000: 0, 0x00018000: 2, 0x007F8000: 0x0080, 0x80008000: 0x8000,
            0x7F7F8000: 0x7F80, 0xFF7F8000: 0xFF80, 0x7F800001: 0x7FC0,
        }
        for bits, expected in cases.items():
            with self.subTest(bits=hex(bits)):
                self.assertEqual(bf16.from_float32_bits(bits), expected)
        self.assertEqual(bf16.quantize_bf16(1.0 + 2**-8), 0x3F80)

    def test_round_trip_all_operand_encodings(self):
        for bits in range(1 << 16):
            expected = 0x7FC0 if (bits & 0x7FFF) > 0x7F80 else bits
            self.assertEqual(bf16.quantize_bf16(bf16.decode_bf16(bits)), expected)


class BF16DotAddTest(unittest.TestCase):
    def test_full_significand_survives_the_product_and_c_aligns_before_rounding(self):
        a, b = [0x3FFF], [0x3FFF]
        self.assertEqual(bf16.dot_add(a, b, frac_bits=14), fp4.float_to_bits(65024 / 16384))
        self.assertEqual(bf16.dot_add(a, b, frac_bits=15), fp4.float_to_bits(65025 / 16384))
        a, b, c = [0x3FC0], [0x3F80], 0xBF800000
        self.assertEqual(bf16.dot_add(a, b, c, frac_bits=0), 0)
        self.assertEqual(bf16.dot_add(a, b, c, frac_bits=1), 0x3F000000)

    def test_product_and_fp32_subnormal_boundaries(self):
        for a, b, expected in ((0x0001, 0x3780, 1), (0x8001, 0x3780, 0x80000001),
                               (0x0001, 0x3700, 0), (0x0003, 0x3700, 2)):
            with self.subTest(a=a, b=b):
                self.assertEqual(bf16.dot_add([a], [b], frac_bits=7), expected)

    def test_finite_products_can_cancel_before_overflow_and_swamp_a_low_term(self):
        a = [0x7F7F, 0xFF7F, 0x0001]
        b = [0x7F7F, 0x7F7F, 0x3F80]
        self.assertEqual(bf16.dot_add(a[:1], b[:1], frac_bits=160), 0x7F800000)
        self.assertEqual(bf16.dot_add(a[1:2], b[1:2], frac_bits=160), 0xFF800000)
        self.assertEqual(bf16.dot_add(a, b, 1, frac_bits=160), 0)
        self.assertEqual(bf16.exact_dot_add(a, b, 1), 0x00010001)
        self.assertEqual(bf16.dot_add(a[:2], b[:2], 0x3F800000, frac_bits=160), 0)

    def test_special_values_and_signs_in_the_fused_sum(self):
        cases = (
            ([0], [0xFF80], 0, 0x7FC00000),
            ([0x8000], [0x7F80], 0, 0x7FC00000),
            ([0x7F81], [0x3F80], 0xFF800000, 0x7FC00000),
            ([0x7F80], [0xBF80], 0, 0xFF800000),
            ([0xFF80], [0xBF80], 0, 0x7F800000),
            ([0x7F80], [0x3F80], 0xFF800000, 0x7FC00000),
            ([0x7F80, 0xFF80], [0x3F80, 0x3F80], 0, 0x7FC00000),
            ([0x3F80], [0x3F80], 0xFF800000, 0xFF800000),
            ([0x3F80], [0x3F80], 0xFFA12345, 0x7FC00000),
            ([0x8000], [0x3F80], 0x80000000, 0),
        )
        for a, b, c, expected in cases:
            with self.subTest(a=a, b=b, c=c):
                self.assertEqual(bf16.dot_add(a, b, c, frac_bits=0), expected)
                self.assertEqual(bf16.exact_dot_add(a, b, c), expected)

    def test_invalid_encoding_lengths_and_width(self):
        cases = (([], [], 0, 0), ([0], [0, 0], 0, 0), ([0] * 65, [0] * 65, 0, 0),
                 ([0x10000], [0], 0, 0), ([-1], [0], 0, 0), ([0], [0], 1 << 32, 0),
                 ([0], [0], 0, 161))
        for a, b, c, p in cases:
            with self.assertRaises(ValueError):
                bf16.dot_add(a, b, c, frac_bits=p)


class BF16ScalaVectorsTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("TENSORGAUGE_BF16_VECTORS"), "set TENSORGAUGE_BF16_VECTORS to the Scala CSV")
    def test_scala_vectors_agree_with_python(self):
        cases = 0
        with open(os.environ["TENSORGAUGE_BF16_VECTORS"], encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                a = [int(code, 16) for code in row["a"].split()]
                b = [int(code, 16) for code in row["b"].split()]
                c = int(row["c_bits"], 16)
                k, frac_bits = int(row["k"]), int(row["frac_bits"])
                with self.subTest(case=row["case"], k=k, frac_bits=frac_bits):
                    self.assertEqual((len(a), len(b)), (k, k))
                    self.assertEqual(bf16.dot_add(a, b, c, frac_bits=frac_bits), int(row["result_bits"], 16))
                    self.assertEqual(bf16.exact_dot_add(a, b, c), int(row["exact_bits"], 16))
                cases += 1
        self.assertGreater(cases, 0)
