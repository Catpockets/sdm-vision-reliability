from pathlib import Path
import sys
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cifar_corruption_grid import FAMILIES, SEVERITIES, validate_scopes
from resume_cifar_corruption_run import (
    cache_exact_neighbors, condition_grid, continue_run, infer_with_threads, save_condition, valid_saved_slice,
)


class CompleteCorruptionTests(unittest.TestCase):
    def test_grid_requires_exact_coverage_without_overlapping_receipts(self):
        first, remaining = FAMILIES[:3], FAMILIES[3:]
        validate_scopes([(first, SEVERITIES), (remaining, SEVERITIES)])
        with self.assertRaisesRegex(ValueError, "missing 5 slices"):
            validate_scopes([(FAMILIES[:-1], SEVERITIES)])
        with self.assertRaisesRegex(ValueError, "Duplicate.*across receipts"):
            validate_scopes([(FAMILIES, SEVERITIES), (first, SEVERITIES)])
        with self.assertRaisesRegex(ValueError, "Unsupported or repeated"):
            validate_scopes([(("typo",), SEVERITIES)])

    def test_resume_reuses_complete_slice_and_detects_truncated_archive(self):
        policy, condition = ("fine100", "temperature"), "shot_noise_s1"
        key = "__".join(policy)
        n = 10000
        truth = np.arange(n) % 100
        records = {(condition, *policy): {"classes": "100", "examples": str(n), "admitted": "0",
                  "full_coverage_accuracy": "1.0", "accepted_accuracy": "", "error_auroc": "", "aurc": "0.0"}}
        frozen = {"mode": "benchmark", "status": "running", "corruptions": ["shot_noise"], "severities": [1]}
        self.assertEqual(condition_grid(frozen), [("shot_noise", 1, condition)])
        with self.assertRaisesRegex(ValueError, "running frozen benchmark"):
            condition_grid({**frozen, "status": "complete_benchmark"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / f"{condition}_outputs.npz"
            np.savez(artifact, dataset_indices=np.arange(n), targets=truth, **{
                key + "__confidence": np.full(n, .9), key + "__prediction": truth,
                key + "__admitted": np.zeros(n, dtype=bool),
            })
            self.assertTrue(valid_saved_slice(root, condition, [policy], records, truth, truth))
            self.assertFalse(valid_saved_slice(root, condition, [policy], {}, truth, truth))
            artifact.write_bytes(artifact.read_bytes()[:100])
            self.assertFalse(valid_saved_slice(root, condition, [policy], records, truth, truth))

    def test_resume_only_infers_the_missing_slice_and_finalizes_atomically(self):
        method = "temperature"
        policy = ("fine100", method)
        key = "__".join(policy)
        n = 10000
        truth = np.arange(n) % 100
        arrays = {"dataset_indices": np.arange(n), "targets": truth}
        signals = {key + "__prediction": truth, key + "__confidence": np.full(n, .9),
                   key + "__admitted": np.zeros(n, dtype=bool)}
        source = {"archive_md5": "example"}
        frozen = {
            "status": "running", "mode": "benchmark", "corruptions": ["shot_noise"],
            "severities": [1, 2], "corruption_source": source, "checkpoint_sha256": "checkpoint",
            "metric_definition": "grouped-threshold-step-aurc-v1",
        }

        def row(condition):
            return {
                "backbone": "resnet18", "condition": condition, "track": policy[0], "method": method,
                "checkpoint_sha256": "checkpoint", "classes": "100", "examples": str(n), "admitted": "0",
                "full_coverage_accuracy": "1.0", "accepted_accuracy": "", "error_auroc": "", "aurc": "0.0",
            }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "CIFAR-100-C").mkdir()
            (root / "CIFAR-100-C/SOURCE.json").write_text(json.dumps(source))
            (root / "frozen_fit.json").write_text(json.dumps(frozen))
            first = "shot_noise_s1"
            records = [row("clean"), row("svhn_ood"), row(first)]
            for condition in ("clean", "svhn_ood", first):
                save_condition(root, condition, arrays, signals, records)
            kept = (root / f"{first}_outputs.npz").read_bytes()
            experiment = Mock()
            experiment.describe.return_value = {"checkpoint_sha256": "checkpoint"}
            experiment.config = {"seed": 42}
            experiment.eval_split = "validation"
            with patch("resume_cifar_corruption_run.METHODS", {"resnet18": {policy}}), \
                    patch("resume_cifar_corruption_run.official_test_labels", return_value=(truth, truth)), \
                    patch("resume_cifar_corruption_run.FrozenExperiment") as factory, \
                    patch("resume_cifar_corruption_run.CorruptionSlice", return_value=list(range(n))) as dataset, \
                    patch("resume_cifar_corruption_run.infer", return_value=dict(arrays)) as infer, \
                    patch("resume_cifar_corruption_run.summarize", return_value=([row("shot_noise_s2")], signals)):
                factory.return_value.freeze.return_value = experiment
                continue_run("resnet18", root, root, root, "cpu", 128)
            self.assertEqual(dataset.call_args.args[1:3], ("shot_noise", 2))
            infer.assert_called_once()
            self.assertEqual((root / f"{first}_outputs.npz").read_bytes(), kept)
            self.assertTrue((root / "shot_noise_s2_outputs.npz").exists())
            final = json.loads((root / "experiment_metadata.json").read_text())
            self.assertEqual(final, {**frozen, "status": "complete_benchmark"})
            self.assertFalse(list(root.glob("*.tmp")))

    def test_inference_thread_limit_restores_original_setting_after_failure(self):
        with patch("resume_cifar_corruption_run.torch.get_num_threads", return_value=4), \
                patch("resume_cifar_corruption_run.torch.set_num_threads") as set_threads, \
                patch("resume_cifar_corruption_run.infer", side_effect=RuntimeError("inference failure")):
            with self.assertRaisesRegex(RuntimeError, "inference failure"):
                infer_with_threads(None, None, "mps", "convnext", 1)
        self.assertEqual([entry.args for entry in set_threads.call_args_list], [(1,), (4,)])

    def test_neighbor_cache_matches_exact_squared_distances_and_defers_unknown_reference(self):
        reference = np.array([[0, 0], [1, 1], [3, 3]], dtype=np.float32)
        queries = np.array([[.25, .25], [2.75, 3]], dtype=np.float32)
        original = Mock(return_value="different reference")
        cached = cache_exact_neighbors({
            "exact_squared_l2_neighbors": original, "reference_embeddings": reference, "DEVICE": "cpu",
        })
        distances, found = cached(reference, queries, neighbors=2, batch_size=1)
        exact = np.square(queries[:, None] - reference).sum(axis=2)
        order = np.argsort(exact)[:, :2]
        np.testing.assert_array_equal(found, order)
        np.testing.assert_array_equal(distances, np.take_along_axis(exact, order, axis=1))
        original.assert_not_called()
        self.assertEqual(cached(reference.copy(), queries, neighbors=2), "different reference")
        original.assert_called_once()


if __name__ == "__main__":
    unittest.main()
