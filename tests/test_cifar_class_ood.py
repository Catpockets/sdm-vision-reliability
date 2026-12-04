from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cifar_class_ood import matched_diagnostic


class ClassOodTests(unittest.TestCase):
    def test_partial_clean_tie_fraction_transfers_to_ood_within_predicted_class(self):
        result = matched_diagnostic(
            clean_predictions=np.array([0, 0, 0, 1]),
            clean_correct=np.array([True, False, True, True]),
            clean_scores=np.array([.9, .8, .8, 1.]),
            ood_predictions=np.array([0, 0, 0, 1]),
            ood_scores=np.array([.81, .8, .8, 1.]),
            target=np.array([True, True, False, False]),
        )
        self.assertEqual(result, {
            "clean_admitted": 2, "expected_clean_errors": .5, "expected_svhn_false_admissions": 2.,
        })

    def test_no_clean_admissions_in_any_class_yield_empty_diagnostic(self):
        result = matched_diagnostic(
            np.array([0]), np.array([True]), np.array([0.]), np.array([0]), np.array([1.]), np.array([False])
        )
        self.assertEqual(result, {
            "clean_admitted": 0, "expected_clean_errors": 0., "expected_svhn_false_admissions": 0.,
        })
