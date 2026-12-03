from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_noise_guard import evaluate_draw, pixel_score


class NoiseGuardTests(unittest.TestCase):
    def test_score_cancels_linear_gradient_and_keeps_signed_pixel_differences(self):
        images = np.array([[[0, 0], [0, 0]], [[0, 4], [8, 12]], [[0, 255], [255, 0]]], dtype=np.uint8)
        rgb = np.repeat(images[..., None], 3, axis=-1)
        np.testing.assert_array_equal(pixel_score(rgb), [0, 0, 510])

    def test_guard_switches_only_flagged_fallback_rows_and_accounts_for_changes(self):
        labels = np.array([1, 2, 3, 4])
        primary = np.array([1, 2, 0, 0])
        fallback = np.array([0, 0, 3, 4])
        base = np.array([True, False, False, False])
        flagged = np.array([True, True, True, False])
        row = evaluate_draw(1, "enlarged", "sdm_local_min1", primary, fallback, labels, base, flagged)
        self.assertEqual((row["flagged"], row["overrides"]), (3, 2))
        self.assertEqual((row["base_fallback_calls"], row["fallback_calls"]), (3, 1))
        self.assertEqual((row["gains_vs_base"], row["losses_vs_base"]), (1, 1))
        self.assertEqual(row["correct"], row["base_correct"])


if __name__ == "__main__":
    unittest.main()
