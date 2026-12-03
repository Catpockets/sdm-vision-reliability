from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_cifar_fashion_ood import inference_export


class TinyFashionTestSet:
    targets = np.array([0, 1])

    def __len__(self):
        return len(self.targets)


class FashionOodTests(unittest.TestCase):
    def test_reuses_complete_export_and_rejects_inconsistent_cached_scores(self):
        dataset = TinyFashionTestSet()
        outputs = {"logits": np.zeros((2, 100)), "embeddings": np.zeros((2, 768)),
                   "targets": dataset.targets}
        predictions = np.array([0, 0])
        admissions = np.array([False, False])
        policy = ("enlarged_100", "sdm_identity")
        probabilities = np.eye(100)[predictions]
        experiment = SimpleNamespace(model=object(), device="cpu", methods=Mock(
            return_value={policy: (probabilities, predictions, admissions, 100)}
        ))
        replay = SimpleNamespace(experiment=experiment, identity={
            "checkpoint_sha256": "checkpoint", "calibration_artifacts_sha256": {"a": "b"},
        })
        hashes = {"t10k-labels-idx1-ubyte": "labels"}
        options = {"dataset_name": "Fashion-MNIST", "label_key": "fashion_labels", "preprocessing": "RGB"}
        with tempfile.TemporaryDirectory() as directory, \
                patch("evaluate_cifar_fashion_ood.infer", return_value=outputs) as infer:
            path = Path(directory) / "fashion.npz"
            first = inference_export(replay, dataset, hashes, path, 2, **options)
            self.assertEqual(inference_export(replay, dataset, hashes, path, 2, **options), first)
            self.assertEqual(infer.call_count, 1)
            experiment.methods.return_value = {policy: (probabilities / 2, predictions, admissions, 100)}
            with self.assertRaisesRegex(ValueError, "inconsistent scores"):
                inference_export(replay, dataset, hashes, path, 2, **options)
