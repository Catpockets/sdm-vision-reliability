from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_id_one_epoch import checkpoint_policy, make_baseline, verify_splits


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

    def test_rejects_predictions_different_from_logits(self):
        archive = {"dataset_indices": np.array([5]), "targets": np.array([4]),
                   "logits": np.eye(10)[[4]], "predictions": np.array([2])}
        with self.assertRaisesRegex(ValueError, "aligned logits and predictions"):
            checkpoint_policy(archive, np.array([5]), np.array([4]), "held-out")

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
