from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_calibration_draws import DRAW_BUDGETS, balanced_draws, summarize_draws


class CalibrationDrawTests(unittest.TestCase):
    def test_redraw_is_reproducible_balanced_and_without_replacement(self):
        labels = np.repeat(np.arange(3), 100)
        draws = balanced_draws(labels, 12)
        again = balanced_draws(labels, 12)
        for budget in DRAW_BUDGETS:
            ids = draws[budget]
            np.testing.assert_array_equal(ids, again[budget])
            np.testing.assert_array_equal(np.bincount(labels[ids]), [budget] * 3)
            self.assertEqual(len(np.unique(ids)), budget * 3)
        self.assertTrue(set(draws[25]) < set(draws[50]) < set(draws[75]))
        self.assertFalse(np.array_equal(draws[25], balanced_draws(labels, 13)[25]))

    def test_empty_admissions_are_neither_wins_nor_ties(self):
        def row(admitted, correct, errors):
            return {
                "region_found": bool(admitted),
                "test_sdm": {"admitted": admitted, "correct_admitted": correct},
                "test_exact_count_temperature": {"expected_errors": errors},
                "test_global_temperature": {"admitted": 20, "correct_admitted": 19},
            }

        result = summarize_draws([row(0, 0, 0), row(10, 9, 1), row(4, 4, 1), row(6, 4, 1)])
        self.assertEqual(result["nonempty_test_admissions"], 3)
        self.assertEqual(result["equal_expected_errors"], 1)
        self.assertEqual(result["sdm_fewer_expected_errors"], 1)
        self.assertEqual(result["temperature_fewer_expected_errors"], 1)
        self.assertEqual(result["empty_sdm_with_global_temperature_at_95_precision"], 1)


if __name__ == "__main__":
    unittest.main()
