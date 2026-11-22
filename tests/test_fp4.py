import csv
import math
from pathlib import Path
import unittest

from tensorgauge.fp4 import bits_to_float, decode_e2m1, dot_add, exact_dot_add, quantize_e2m1


class FP4ReferenceTest(unittest.TestCase):
    def test_scala_bit_patterns(self):
        fixture = Path(__file__).with_name("fp4_dot_add_vectors.csv")
        with fixture.open(newline="", encoding="ascii") as vectors:
            for row in csv.DictReader(vectors):
                with self.subTest(case=row["case"], frac_bits=row["frac_bits"]):
                    a = [int(code, 16) for code in row["a"]]
                    b = [int(code, 16) for code in row["b"]]
                    c_bits = int(row["c_bits"], 16)
                    self.assertEqual(
                        dot_add(a, b, c_bits, frac_bits=int(row["frac_bits"])),
                        int(row["result_bits"], 16),
                    )
                    self.assertEqual(exact_dot_add(a, b, c_bits), int(row["exact_bits"], 16))

    def test_e2m1_round_trip_and_midpoints(self):
        magnitudes = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
        for code, magnitude in enumerate(magnitudes):
            self.assertEqual(decode_e2m1(code), magnitude)
            self.assertEqual(decode_e2m1(code | 8), -magnitude)
            self.assertEqual(quantize_e2m1(decode_e2m1(code)), code)
            self.assertEqual(quantize_e2m1(decode_e2m1(code | 8)), code | 8)
        self.assertEqual(math.copysign(1.0, decode_e2m1(8)), -1.0)
        for code, (low, high) in enumerate(zip(magnitudes, magnitudes[1:])):
            midpoint = (low + high) / 2
            even = code + (code & 1)
            self.assertEqual(quantize_e2m1(midpoint), even)
            self.assertEqual(quantize_e2m1(-midpoint), even | 8)
            self.assertEqual(quantize_e2m1(math.nextafter(midpoint, low)), code)
            self.assertEqual(quantize_e2m1(math.nextafter(midpoint, high)), code + 1)
        self.assertEqual(quantize_e2m1(1e300), 7)
        self.assertEqual(quantize_e2m1(-1e300), 15)
        self.assertEqual(bits_to_float(0x80000001), -(2.0 ** -149))

    def test_rejects_unsupported_inputs(self):
        for a, b, c_bits, frac_bits in (
            ([], [], 0, 0), ([1], [1, 2], 0, 0), ([0] * 65, [0] * 65, 0, 0),
            ([16], [1], 0, 0), ([1], [-1], 0, 0), ([1.0], [1], 0, 0),
            ([1], [1], 1 << 32, 0), ([1], [1], -1, 0),
            ([1], [1], 0, -1), ([1], [1], 0, 161),
        ):
            with self.subTest(a=a, b=b, c_bits=c_bits, frac_bits=frac_bits):
                with self.assertRaises(ValueError):
                    dot_add(a, b, c_bits, frac_bits=frac_bits)
        for value in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                quantize_e2m1(value)
