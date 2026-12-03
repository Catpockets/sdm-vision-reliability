from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cifar_glass_blur import paired_counts


class GlassBlurTests(unittest.TestCase):
    def test_distinguishes_new_admissions_from_new_prediction_errors(self):
        labels = np.array([0, 0, 0, 0, 0, 0])
        clean = np.array([0, 0, 1, 1, 1, 0])
        shifted = np.array([1, 0, 1, 2, 0, 1])
        clean_mask = np.array([True, True, False, False, False, False])
        shifted_mask = np.array([True, True, True, True, True, False])
        row = paired_counts(labels, np.array([0, 0, 1]), clean, clean_mask, shifted, shifted_mask)

        self.assertEqual(row["admitted"], {"admitted": 5, "correct_admitted": 2})
        self.assertEqual(row["admitted_errors_within_superclass"], 2)
        self.assertEqual(row["admissions_by_predicted_class"][1],
                         {"predicted_class": 1, "predicted": 3, "admitted": 2, "correct_admitted": 0})
        self.assertEqual(row["shared_with_clean_admissions"], {"admitted": 2, "correct_admitted": 1})
        self.assertEqual(row["new_admissions"], {"admitted": 3, "correct_admitted": 1})
        transitions = row["admissions_by_prediction_transition"]
        self.assertEqual(transitions["clean_correct_prediction_flipped"], {"admitted": 1, "correct_admitted": 0})
        self.assertEqual(transitions["clean_wrong_prediction_retained"], {"admitted": 1, "correct_admitted": 0})
        self.assertEqual(transitions["clean_wrong_prediction_changed"], {"admitted": 2, "correct_admitted": 1})
        self.assertEqual(row["admitted_errors_by_true_and_predicted_class"], [
            {"true_class": 0, "predicted_class": 1, "errors": 2},
            {"true_class": 0, "predicted_class": 2, "errors": 1},
        ])
