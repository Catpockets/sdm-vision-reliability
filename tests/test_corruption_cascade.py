from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_corruption_cascade import join_draw
from evaluate_class_local_corruption import SUPPORT_LEVELS
from evaluate_subset_cascade import TRACKS


class CorruptionCascadeTests(unittest.TestCase):
    def setUp(self):
        self.classes = np.array([2, 9])
        self.fallback = np.array([9, 9, 2, 9])
        self.condition = ("gaussian_noise", 3)
        self.arrays = {
            "fine_labels": np.array([2, 9, 2, 9]),
            "gaussian_noise_3_predictions": np.array([2, 2, 9, 9]),
        }
        for track in TRACKS:
            methods = ["sdm_shared", "temperature_global"]
            for support in SUPPORT_LEVELS:
                methods.extend((f"sdm_local_min{support}", f"temperature_matched_min{support}"))
            for method in methods:
                self.arrays[f"gaussian_noise_3_{track}_{method}_admitted"] = np.array([True, True, False, False])

    def test_fallback_join_counts_paired_gains_and_losses(self):
        rows = join_draw(1, self.classes, self.arrays, self.condition, self.fallback)
        self.assertEqual(len(rows), 14)
        baseline, primary, shared = rows[:3]
        self.assertEqual((baseline["correct"], baseline["fallback_calls"]), (3, 4))
        self.assertEqual((primary["correct"], primary["fallback_calls"]), (2, 0))
        self.assertEqual((shared["correct"], shared["fallback_calls"]), (3, 2))
        self.assertEqual((shared["gains_vs_fallback_only"], shared["losses_vs_fallback_only"]), (1, 1))

    def test_rejects_non_boolean_masks(self):
        key = "gaussian_noise_3_standard_sdm_shared_admitted"
        self.arrays[key] = self.arrays[key].astype(int)
        with self.assertRaisesRegex(ValueError, "Invalid admission mask"):
            join_draw(1, self.classes, self.arrays, self.condition, self.fallback)


if __name__ == "__main__":
    unittest.main()
