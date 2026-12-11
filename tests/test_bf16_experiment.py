import unittest

from tensorgauge.bf16_experiment import WIDTHS, sweep


class BF16ExperimentTest(unittest.TestCase):
    def test_sweep_uses_five_groups_and_holds_quantization_and_rounding_baselines_fixed(self):
        rows = sweep()
        self.assertEqual(tuple(row["frac_bits"] for row in rows), WIDTHS)
        self.assertEqual({row["group_size"] for row in rows}, {16})
        self.assertEqual({row["group_count"] for row in rows}, {5})
        self.assertEqual({row["reduction"] for row in rows}, {65})
        for key in ("bf16_quantization_mse", "group_rounding_mse"):
            self.assertEqual(len({row[key] for row in rows}), 1)
            self.assertGreater(rows[0][key], 0.0)
        self.assertGreater(rows[0]["hidden_bit_mismatches"], 0)
        self.assertEqual(rows[-1]["hidden_bit_mismatches"], 0)
        self.assertEqual(rows[-1]["logits_vs_ideal_bf16_mse"], 0.0)
        self.assertGreater(rows[-1]["logits_vs_fp32_mse"], 0.0)
