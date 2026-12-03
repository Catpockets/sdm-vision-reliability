from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cifar_corruption_slices import N_TEST, audited_policy, grouped_aurc, validate_population


class CIFARCorruptionSlicesTests(unittest.TestCase):
    def test_equal_confidence_rows_are_not_split_in_risk_integral(self):
        confidence = np.array([.9, .9, .5, .4])
        first = np.array([True, False, True, False])
        second = first[[1, 0, 2, 3]]
        self.assertAlmostEqual(grouped_aurc(confidence, first), 11 / 24)
        self.assertEqual(grouped_aurc(confidence, first), grouped_aurc(confidence, second))

    def test_population_must_match_both_labels_and_official_index_order(self):
        official = np.arange(N_TEST) % 100
        validate_population({"dataset_indices": np.arange(N_TEST), "targets": official}, official)
        with self.assertRaisesRegex(ValueError, "not aligned"):
            validate_population({"dataset_indices": np.arange(N_TEST)[::-1], "targets": official}, official)

    def test_no_errors_produces_no_error_auroc(self):
        arrays = {
            "test__confidence": np.array([.9, .8]),
            "test__prediction": np.array([0, 1]),
            "test__admitted": np.array([False, False]),
        }
        record = {"classes": "2", "examples": "2", "admitted": "0", "full_coverage_accuracy": "1.0",
                  "accepted_accuracy": "", "error_auroc": "", "aurc": "0.0"}
        result = audited_policy(arrays, "test", np.array([0, 1]), record)
        self.assertIsNone(result["error_auroc"])
        self.assertEqual(result["correct_admitted"], 0)
        with self.assertRaisesRegex(ValueError, "Metrics disagree"):
            audited_policy(arrays, "test", np.array([0, 1]), {**record, "admitted": "1"})


if __name__ == "__main__":
    unittest.main()
