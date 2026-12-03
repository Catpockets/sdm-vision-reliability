from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_cifar_risk_coverage import curve_metrics


class CifarRiskCoverageTests(unittest.TestCase):
    def test_all_tied_scores_enter_together_at_the_exact_target(self):
        confidence = np.full(20, .9)
        correct = np.arange(20) < 19
        row, counts, risk = curve_metrics(confidence, correct)
        self.assertEqual(row['retrospective_at_95'], 20)
        np.testing.assert_array_equal(counts, [20])
        np.testing.assert_allclose(risk, [.05])
        self.assertAlmostEqual(row['ece_15'], .05)
        correct[18] = False
        self.assertEqual(curve_metrics(confidence, correct)[0]['retrospective_at_95'], 0)

    def test_calibration_error_accounts_for_zero_and_one(self):
        confidence = np.array([0., 1.])
        row, _, _ = curve_metrics(confidence, np.array([True, False]))
        self.assertEqual(row['ece_15'], 1.)
