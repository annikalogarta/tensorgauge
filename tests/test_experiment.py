import unittest

from tensorgauge.experiment import PRECISIONS, _directed_cases, sweep


class ArchitectureComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {(row["architecture"], row["frac_bits"]): row for row in sweep(compare=True)}

    def test_sweep_shares_reference_and_reaches_same_wide_fda_and_sda_outputs(self):
        self.assertEqual(len(self.rows), 2 * len(PRECISIONS))
        quantization = {row["input_quantization_mse"] for row in self.rows.values()}
        self.assertEqual(len(quantization), 1)
        self.assertEqual(self.rows["sda", 160]["hidden_bit_mismatches_vs_cpu_fda"], 0)
        self.assertGreater(self.rows["sda", 0]["hidden_bit_mismatches_vs_cpu_fda"], 0)
        self.assertEqual(
            self.rows["sda", 7]["grouped_accumulation_mse"],
            self.rows["sda", 160]["grouped_accumulation_mse"],
        )

    def test_directed_controls_include_one_win_for_each_design(self):
        rows = _directed_cases()
        self.assertEqual(rows[0]["sda_bits"], rows[0]["exact_bits"])
        self.assertNotEqual(rows[0]["fda_bits"], rows[0]["exact_bits"])
        self.assertEqual(rows[1]["fda_bits"], rows[1]["exact_bits"])
        self.assertNotEqual(rows[1]["sda_bits"], rows[1]["exact_bits"])
