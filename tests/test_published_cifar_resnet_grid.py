import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_cifar_corruption_grid import GRID, validate_scopes
from audit_cifar_far_ood import METHODS


class PublishedResNetGridTests(unittest.TestCase):
    def test_public_report_has_every_policy_and_slice_once(self):
        assets = ROOT / "docs" / "assets"
        report = json.loads((assets / "cifar-resnet-complete-grid.json").read_text())
        self.assertEqual(len(report["results"]), 1)
        model = report["results"][0]
        self.assertEqual(model["backbone"], "resnet18")
        self.assertEqual(model["id_reference_split"], "validation")
        validate_scopes([(r["families"], r["severities"]) for r in model["receipts"]])
        rows = {(r["condition"], r["track"], r["method"]): r for r in model["rows"]}
        self.assertEqual(len(model["rows"]), len(rows))
        self.assertEqual(rows.keys(), {(f"{family}_s{severity}", track, method)
                                      for family, severity in GRID for track, method in METHODS["resnet18"]})
        for row in rows.values():
            self.assertEqual(row["examples"], 10000)
            self.assertTrue(0 <= row["admitted"] <= 10000 and 0 <= row["correct"] <= 10000)
            self.assertTrue(0 <= row["correct_admitted"] <= min(row["correct"], row["admitted"]))
        shared = json.loads((assets / "cifar-far-ood" / "summary.json").read_text())
        resnet = next(row for row in shared["results"] if row["backbone"] == "resnet18")
        self.assertEqual(model["checkpoint_sha256"], resnet["checkpoint_sha256"])
        for name, digest in model["anchors"].items():
            self.assertEqual(digest, resnet["artifacts"][name])


if __name__ == "__main__":
    unittest.main()
