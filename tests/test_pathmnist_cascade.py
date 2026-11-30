import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_pathmnist_cascade import CALIBRATION_SEEDS, METHODS, MODEL_SEEDS, TRACKS, run
from shift_metrics import fingerprint


class PathMNISTCascadeTests(unittest.TestCase):
    def test_replay_joins_ids_screens_exclusions_and_rejects_count_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ids = np.array([0, 2, 5, 7, 8])
            test_labels = np.array([0, 0, 1, 1, 0])
            excluded = np.array([False, False, False, False, True])
            for compact in (False, True):
                for seed in MODEL_SEEDS:
                    folder = root / f"{'compact-' if compact else ''}b750-s{seed}"
                    folder.mkdir()
                    np.savez(folder / "splits.npz", evaluation=ids, excluded=excluded, train=[2, 3],
                             reference=[2], source_pool=[5], target_pool=[1])
                    predicted = np.array([0, 1, 1, 0, 0] if compact else [1, 0, 1, 1, 1])
                    selected = {
                        "sdm_local_min10": np.array([True, False, True, False, True]),
                        "temperature_matched_min10": np.array([False, True, True, False, False]),
                        "temperature_retrospective_min10": np.array([True, False, False, True, False]),
                    }
                    rows = []
                    order = [4, 2, 0, 3, 1] if compact else [2, 3, 1, 0, 4]
                    for origin in ("source", "target"):
                        for draw in CALIBRATION_SEEDS:
                            gates = {}
                            for track in TRACKS:
                                for method in METHODS:
                                    mask = selected[method]
                                    gates[f"{track}_{method}_admitted"] = mask[order]
                                    rows.append({
                                        "origin": origin, "calibration_seed": draw, "track": track, "method": method,
                                        "admitted": int((mask & ~excluded).sum()),
                                        "correct_admitted": int((mask & ~excluded & (predicted == test_labels)).sum()),
                                    })
                            np.savez(folder / f"{origin}-{draw}.npz", dataset_indices=ids[order],
                                     fine_labels=test_labels[order], predictions=predicted[order],
                                     excluded=excluded[order], **gates)
                    (folder / "results.json").write_text(json.dumps({
                        "train_seed": seed, "train_per_class": 750, "epochs": 16, "reference_per_class": 250,
                        "backbone": "compact" if compact else "standard", "data_sha256": "fixture",
                        "calibration_seeds": list(CALIBRATION_SEEDS),
                        "calibration_per_class": {"standard": 25, "enlarged": 50},
                        "splits_sha256": fingerprint(folder / "splits.npz"),
                        "evaluation": {"examples": 4, "correct_admitted": 2 if compact else 3}, "rows": rows,
                    }))
            run(root, root / "output")
            with (root / "output" / "cascade.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 342)
            self.assertEqual((rows[0]["method"], rows[0]["correct"]), ("compact_only", "2"))
            self.assertEqual((rows[1]["method"], rows[1]["correct"]), ("standard_only", "3"))
            self.assertEqual((rows[2]["fallback_calls"], rows[2]["correct"], rows[2]["net_correct_vs_fallback_only"]),
                             ("2", "4", "1"))
            self.assertEqual(rows[1]["compact_invocations"], "0")
            self.assertEqual(rows[2]["compact_invocations"], "4")
            self.assertEqual(rows[2]["compact_accepted"], "2")
            self.assertEqual(rows[2]["net_correct_vs_compact_only"], "2")
            self.assertEqual(rows[3]["class_budget_l1_vs_sdm"], "2")
            receipt = json.loads((root / "output" / "inputs.json").read_text())
            self.assertEqual(len(receipt["inputs"]), 6)

            artifact = root / "compact-b750-s42" / "source-110.npz"
            with np.load(artifact, allow_pickle=False) as arrays:
                wrong = dict(arrays)
            wrong["standard_sdm_local_min10_admitted"][2] = False
            np.savez(artifact, **wrong)
            with self.assertRaisesRegex(ValueError, "Admission counts"):
                run(root, root / "changed")
            self.assertFalse((root / "changed").exists())


if __name__ == "__main__":
    unittest.main()
