import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_subset_sdm_regions import cutoff_candidates
from evaluate_class_local_sdm import (
    local_admitted, local_gates, match_by_predicted_class, matched_temperature_admitted, run,
)
from shift_metrics import metric_functions


class ClassLocalTests(unittest.TestCase):
    def test_class_gates_can_pass_at_different_cutoffs(self):
        probabilities = np.array([[.98, .02], [.50, .50], [.01, .99]], dtype=np.float32)
        similarity = np.array([1, 1, 2], dtype=np.float32)
        labels = np.array([0, 1, 1])
        namespace = metric_functions()
        self.assertFalse(namespace["fit_high_reliability_region"](probabilities, similarity, labels)["found"])
        candidates = list(cutoff_candidates(
            probabilities, similarity, labels, .95, namespace["upstream_empirical_quantile"]
        ))
        gates = local_gates(iter(candidates), 2, 1)
        self.assertEqual([gate["q_prime_min"] for gate in gates], [1., 2.])
        self.assertEqual([gate["calibration_support"] for gate in gates], [1, 1])
        self.assertEqual(local_gates(candidates, 2, 2), [None, None])

    def test_applies_frozen_gate_for_predicted_class(self):
        gates = [{"q_prime_min": 1., "score_min": .96}, None, {"q_prime_min": 2., "score_min": .99}]
        result = local_admitted(np.array([0, 0, 1, 2, 2]), np.array([1., 2., 3., 1., 2.]),
                                np.array([.96, .95, 1., 1., .99]), gates)
        np.testing.assert_array_equal(result, [True, False, False, False, True])

    def test_temperature_matches_each_class_and_preserves_ties(self):
        matches = match_by_predicted_class(
            np.array([0, 0, 0, 1, 1]), np.array([.9, .8, .8, .95, .70]),
            np.array([True, True, False, False, True]), 3,
        )
        self.assertEqual([(m["sdm_admitted"], m["temperature_admitted"]) for m in matches],
                         [(2, 1), (1, 1), (0, 0)])
        self.assertEqual([m["threshold"] for m in matches], [.9, .95, None])
        np.testing.assert_array_equal(
            matched_temperature_admitted(np.array([0, 0, 1, 2]), np.array([.90, .89, .95, 1.]), matches),
            [True, False, True, False],
        )

    def test_writes_cutoffs_before_accessing_test_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = {"mode": "benchmark", "draws": [{"seed": i} for i in range(5)]}
            raw = json.dumps(plan).encode()
            digest = hashlib.sha256(raw).hexdigest()
            (root / "plan.json").write_bytes(raw)
            (root / "verified-results.json").write_text(json.dumps({
                "candidate": "fixture", "draws": plan["draws"], "sha256": {"plan.json": digest},
            }))
            routing = root / "routing.json"
            routing.write_text(json.dumps({"primary_plan_sha256": digest, "primary_revision": "fixture"}))
            output = root / "output"
            with patch("evaluate_class_local_sdm.freeze", return_value={"fixture": "frozen"}) as fit:
                with self.assertRaises(FileNotFoundError):
                    run(root, routing, root / "missing-test-receipt.json", output, torch.device("cpu"))
                fit.assert_called_once()
            self.assertEqual(json.loads((output / "frozen-policies.json").read_text())["draws"], {"fixture": "frozen"})


if __name__ == "__main__":
    unittest.main()
