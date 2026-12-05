import unittest

from tensorgauge.mxfp4_experiment import WIDTHS, sweep


class MXFP4ExperimentTest(unittest.TestCase):
    def test_sweep_uses_three_blocks_and_holds_quantization_fixed(self):
        rows = sweep()
        self.assertEqual(tuple(row["frac_bits"] for row in rows), WIDTHS)
        self.assertEqual({row["block_count"] for row in rows}, {3})
        self.assertEqual({row["reduction"] for row in rows}, {65})
        self.assertEqual(len({row["mxfp4_quantization_mse"] for row in rows}), 1)
        self.assertGreater(rows[0]["hidden_bit_mismatches"], 0)
        self.assertEqual(rows[-1]["hidden_bit_mismatches"], 0)
        self.assertEqual(rows[-1]["logits_vs_ideal_mxfp4_mse"], 0.0)
