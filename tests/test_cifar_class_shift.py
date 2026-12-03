import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cifar_class_shift import evaluate_slice


class ClassShiftTests(unittest.TestCase):
    def test_replays_only_score_eligible_rows_and_requires_the_similarity_floor(self):
        predictions = np.array([0, 0, 0, 1])
        logits = np.eye(2)[predictions]
        confidence = np.array([0.95, 0.90, 0.89, 0.99])
        gates = [{"score_min": 0.90, "q_prime_min": 2.0, "calibration_support": 20}, None]
        rules = {"enlarged_100": {
            "gates": gates, "calibration_temperature_matches": [{"threshold": 0.90}, {"threshold": None}],
        }}
        experiment = SimpleNamespace(
            ns={
                "normalize_embeddings": lambda x: x,
                "conservative_distance_quantile": lambda nearest, cdfs: nearest,
                "sdm_activation": lambda logits, q, distance: np.column_stack((distance, 1 - distance)),
                "rescaled_similarity": lambda q, probability: q,
            },
            tracks={"enlarged_100": {"cdfs": []}},
        )
        archive = {"logits": logits, "embeddings": np.arange(4)[:, None]}
        for method in ("sdm_identity", "temperature"):
            key = f"enlarged_100__{method}"
            archive[f"{key}__confidence"] = confidence
            archive[f"{key}__prediction"] = predictions
            archive[f"{key}__admitted"] = np.zeros(4, dtype=bool)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slice.npz"
            np.savez(path, **archive)
            with patch("audit_cifar_class_shift.streamed_signals",
                       return_value=(confidence[:2], np.array([1, 2]))) as signal:
                row = evaluate_slice(experiment, rules, path, np.array([0, 0, 1, 0]))["enlarged_100"]
                np.testing.assert_array_equal(signal.call_args.args[1], [[0], [1]])
            self.assertEqual(row["score_eligible"], 2)
            self.assertEqual(row["frozen_local_sdm"], {"admitted": 1, "correct_admitted": 1})
            with patch("audit_cifar_class_shift.streamed_signals",
                       return_value=(np.array([0.5, 0.5]), np.array([2, 2]))):
                with self.assertRaisesRegex(AssertionError, "SDM confidence replay"):
                    evaluate_slice(experiment, rules, path, np.array([0, 0, 1, 0]))


if __name__ == "__main__":
    unittest.main()
