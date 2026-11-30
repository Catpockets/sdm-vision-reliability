import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_pathmnist_recalibration import (
    CLASS_COUNT, ENLARGED, POOL_PER_CLASS, STANDARD, TRAIN_PER_CLASS, apply_routes, balanced_ids,
    model_pixels, training_ids,
)
from shift_metrics import metric_functions


class PathMNISTRecalibrationTests(unittest.TestCase):
    def test_balanced_sampling_is_repeatable_and_checks_support(self):
        labels = np.tile(np.arange(CLASS_COUNT), POOL_PER_CLASS)
        ids = balanced_ids(labels, ENLARGED, 110)
        np.testing.assert_array_equal(ids, balanced_ids(labels, ENLARGED, 110))
        np.testing.assert_array_equal(labels[ids], np.repeat(np.arange(CLASS_COUNT), ENLARGED))
        self.assertEqual(len(np.unique(ids)), len(ids))
        with self.assertRaisesRegex(ValueError, "fewer than"):
            balanced_ids(labels, POOL_PER_CLASS + 1, 110)

    def test_larger_training_budget_preserves_the_baseline_reference_and_split(self):
        count = TRAIN_PER_CLASS + 50
        labels = np.tile(np.arange(CLASS_COUNT), count)
        baseline, baseline_reference = training_ids(labels, TRAIN_PER_CLASS)
        expanded, expanded_reference = training_ids(labels, count)
        np.testing.assert_array_equal(baseline, balanced_ids(labels, TRAIN_PER_CLASS, 42))
        np.testing.assert_array_equal(baseline, baseline_reference)
        np.testing.assert_array_equal(baseline, expanded_reference)
        np.testing.assert_array_equal(baseline, expanded[:len(baseline)])
        np.testing.assert_array_equal(np.bincount(labels[expanded]), np.full(CLASS_COUNT, count))
        self.assertEqual(len(np.unique(expanded)), len(expanded))
        with self.assertRaisesRegex(ValueError, "at least"):
            training_ids(labels, TRAIN_PER_CLASS - 1)
        with self.assertRaisesRegex(ValueError, "fewer than"):
            training_ids(labels, count + 1)

    def test_padding_preserves_rgb_pixels(self):
        pixels = np.random.default_rng(110).integers(0, 256, (2, 28, 28, 3), dtype=np.uint8)
        padded = model_pixels(pixels)
        self.assertEqual(padded.shape, (2, 3, 36, 36))
        np.testing.assert_array_equal(padded[:, :, 4:-4, 4:-4].transpose(0, 2, 3, 1), pixels)

    def test_frozen_routes_depend_on_calibration_and_screen_seen_pixels(self):
        def clustered(per_class, seed):
            labels = np.repeat(np.arange(CLASS_COUNT), per_class)
            logits = np.eye(CLASS_COUNT, dtype=np.float32)[labels] * 12
            noise = np.random.default_rng(seed).normal(0, .04, logits.shape).astype(np.float32)
            return {"logits": logits, "embeddings": logits + noise,
                    "targets": labels, "predictions": labels}

        reference, pool, evaluation = clustered(12, 1), clustered(POOL_PER_CLASS, 2), clustered(4, 3)
        excluded = np.zeros(len(evaluation["targets"]), dtype=bool)
        excluded[0] = True
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            frozen = Path(directory) / "frozen.json"
            rows, arrays = apply_routes(metric_functions(), reference, pool, evaluation, 110, device, excluded, frozen)
            original = frozen.read_text()
            modified = {**evaluation, "targets": (evaluation["targets"] + 1) % CLASS_COUNT}
            changed_rows, changed_arrays = apply_routes(
                metric_functions(), reference, pool, modified, 110, device, excluded, frozen,
            )
            self.assertEqual(original, frozen.read_text())
        positions = np.array(json.loads(original)["calibration_pool_positions"]).reshape(CLASS_COUNT, ENLARGED)
        np.testing.assert_array_equal(pool["targets"][positions[:, :STANDARD]].ravel(),
                                      np.repeat(np.arange(CLASS_COUNT), STANDARD))
        self.assertEqual(len(rows), 12)
        self.assertGreater(sum(row["correct_admitted"] for row in rows), 0)
        for track in ("standard", "enlarged"):
            sdm = arrays[f"{track}_sdm_local_min10_admitted"]
            matched = arrays[f"{track}_temperature_retrospective_min10_admitted"]
            for label in range(CLASS_COUNT):
                eligible = (evaluation["predictions"] == label) & ~excluded
                target = int((sdm & eligible).sum())
                temperature = arrays[f"{track}_temperature_confidence"][eligible]
                _, ties = np.unique(temperature, return_counts=True)
                attainable = [0, *np.cumsum(ties[::-1])]
                expected = min(attainable, key=lambda count: (abs(count - target), count))
                self.assertEqual(int((matched & eligible).sum()), expected)
        for row, changed in zip(rows, changed_rows):
            key = f"{row['track']}_{row['method']}_admitted"
            np.testing.assert_array_equal(arrays[key], changed_arrays[key])
            self.assertEqual(row["admitted"], int((arrays[key] & ~excluded).sum()))
            self.assertEqual(changed["correct_admitted"], 0)


if __name__ == "__main__":
    unittest.main()
