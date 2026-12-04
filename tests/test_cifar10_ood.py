from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_cifar10_ood import overlap_indices, select_replay


class Cifar10OodTests(unittest.TestCase):
    def test_overlap_includes_all_target_instances_and_uses_exact_pixels(self):
        target = np.array([[1, 2], [1, 3], [1, 2]], dtype=np.uint8)
        source = np.array([[1, 2], [1, 2], [1, 4]], dtype=np.uint8)
        self.assertEqual(overlap_indices(target, source), [0, 2])
        self.assertEqual(overlap_indices(target, source[-1:]), [])

    def test_exclusions_apply_to_predictions_scores_and_masks(self):
        predictions = np.array([0, 1, 2])
        scores = {"track": (np.array([.7, .8, .9]), np.array([True, True, False]))}
        masks = {"track": np.array([True, False, True])}
        pred, kept_scores, kept_masks = select_replay((predictions, scores, masks), np.array([True, False, True]))
        np.testing.assert_array_equal(pred, [0, 2])
        np.testing.assert_array_equal(kept_scores["track"][0], [.7, .9])
        np.testing.assert_array_equal(kept_scores["track"][1], [True, False])
        np.testing.assert_array_equal(kept_masks["track"], [True, True])
