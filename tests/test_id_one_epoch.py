from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_id_one_epoch import checkpoint_policy, compare_matched_selection, make_baseline, saved_calibration_signals, verify_splits


class IDOneEpochTests(unittest.TestCase):
    def test_validate_nested_and_class_balanced_splits(self):
        grid = np.arange(1300).reshape(10, 130)
        labels = np.repeat(np.arange(10), 130)
        splits = {
            "train": grid[:, 125:].ravel(), "validation": grid[:, 100:125].ravel(),
            "standard": grid[:, :25].ravel(), "enlarged": grid[:, :100].ravel(),
        }
        verify_splits(splits, labels)
        invalid = {**splits, "standard": splits["validation"]}
        with self.assertRaisesRegex(ValueError, "nested calibration"):
            verify_splits(invalid, labels)

    def test_threshold_depends_on_calibration_and_test_labels_only_score_it(self):
        logits = np.tile([12., 0.], (100, 1))
        calibration = {"logits": logits, "predictions": np.zeros(100, dtype=int),
                       "targets": np.zeros(100, dtype=int)}
        namespace = {"temperature_probabilities": lambda values, temp: np.tile([.9, .1], (len(values), 1))}
        first = make_baseline(calibration, calibration, 1., namespace)
        second = make_baseline(calibration, {**calibration, "targets": np.ones(100)}, 1., namespace)
        self.assertEqual(first, {"threshold": .9, "admitted": 100, "correct_admitted": 100})
        self.assertEqual(second, {**first, "correct_admitted": 0})

    def test_validate_full_class_population_for_emnist(self):
        grid = np.arange(47 * 126).reshape(47, 126)
        labels = np.repeat(np.arange(47), 126)
        splits = {"train": grid[:, 125:].ravel(), "validation": grid[:, 100:125].ravel(),
                  "standard": grid[:, :25].ravel(), "enlarged": grid[:, :100].ravel()}
        verify_splits(splits, labels, classes=47)
        with self.assertRaisesRegex(ValueError, "per-class label budget"):
            verify_splits(splits, labels, classes=10)

    def test_rejects_predictions_different_from_logits(self):
        archive = {"dataset_indices": np.array([5]), "targets": np.array([4]),
                   "logits": np.eye(10)[[4]], "predictions": np.array([2])}
        with self.assertRaisesRegex(ValueError, "aligned logits and predictions"):
            checkpoint_policy(archive, np.array([5]), np.array([4]), "held-out")

    def test_exact_count_selection_preserves_class_budgets_and_bounds_ties(self):
        result = compare_matched_selection(
            np.array([0, 0, 0, 1, 1]), np.array([True, False, True, False, True]),
            np.array([.95, .90, .90, .91, .89]), np.array([True, False, True, False, False]),
            [{"threshold": .95}, {"threshold": .89}],
        )
        self.assertEqual(result["test_sdm"], {"admitted": 2, "correct_admitted": 2})
        self.assertEqual(result["test_frozen_temperature"], {"admitted": 3, "correct_admitted": 2})
        self.assertEqual(result["test_exact_count_temperature"],
                         {"expected_errors": .5, "min_errors": 0, "max_errors": 1})
        self.assertEqual([r["test_exact_count_temperature"]["partial_tie_size"]
                          for r in result["by_predicted_class"]], [2, 0])

    def test_saved_calibration_replay_requires_both_signals_and_valid_counts(self):
        distances = np.array([0., 1.5], dtype=np.float32)
        q = np.array([0., 2.], dtype=np.float32)
        self.assertIsNone(saved_calibration_signals({}, 2, 2))
        with self.assertRaisesRegex(ValueError, "Incomplete saved calibration signals"):
            saved_calibration_signals({"q": q}, 2, 2)
        saved = {"nearest_distance_squared": distances, "q": q}
        actual_distances, actual_q = saved_calibration_signals(saved, 2, 2)
        np.testing.assert_array_equal(actual_distances, distances)
        np.testing.assert_array_equal(actual_q, q)
        with self.assertRaisesRegex(ValueError, "Invalid saved calibration signals"):
            saved_calibration_signals(saved, 3, 2)
        with self.assertRaisesRegex(ValueError, "Invalid saved calibration similarity counts"):
            saved_calibration_signals(saved, 2, 1)

    def test_headless_progress_counts_a_batch_after_the_consumer_finishes(self):
        from run_dataset_notebook import ProgressLoader

        stream = StringIO()
        loader = ProgressLoader([1, 2, 3], 2)
        with redirect_stdout(stream):
            iterator = iter(loader)
            self.assertEqual(next(iterator), 1)
            self.assertEqual(next(iterator), 2)
            self.assertEqual(stream.getvalue(), "")
            self.assertEqual(next(iterator), 3)
            self.assertIn("2/3", stream.getvalue())
            with self.assertRaises(StopIteration):
                next(iterator)
        self.assertIn("3/3", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
