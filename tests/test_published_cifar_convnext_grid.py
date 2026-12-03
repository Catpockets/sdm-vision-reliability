import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_cifar_corruption_grid import GRID, validate_scopes
from audit_cifar_far_ood import METHODS


class PublishedConvNeXtGridTests(unittest.TestCase):
    def test_full_grid_and_clean_reference_share_the_verified_checkpoint(self):
        assets = ROOT / "docs" / "assets"
        report = json.loads((assets / "cifar-convnext-complete-grid.json").read_text())
        companion = json.loads((assets / "cifar-resnet-complete-grid.json").read_text())
        self.assertEqual(report["test_file_sha256"], companion["test_file_sha256"])
        self.assertEqual(len(report["results"]), 1)
        model = report["results"][0]
        self.assertEqual(model["backbone"], "convnext")
        self.assertEqual(model["id_reference_split"], "official_test")
        validate_scopes([(r["families"], r["severities"]) for r in model["receipts"]])
        conditions = {f"{family}_s{severity}" for family, severity in GRID} | {"clean"}
        rows = {(r["condition"], r["track"], r["method"]): r for r in model["rows"]}
        self.assertEqual(len(rows), len(model["rows"]))
        self.assertEqual(rows.keys(), {(c, t, m) for c in conditions for t, m in METHODS["convnext"]})
        for row in rows.values():
            self.assertEqual(row["examples"], 10000)
            self.assertTrue(0 <= row["admitted"] <= 10000 and 0 <= row["correct"] <= 10000)
            self.assertTrue(0 <= row["correct_admitted"] <= min(row["correct"], row["admitted"]))
        anchor = json.loads((assets / "cifar-far-ood" / "summary.json").read_text())
        known = next(row for row in anchor["results"] if row["backbone"] == "convnext")
        self.assertEqual(model["checkpoint_sha256"], known["checkpoint_sha256"])
        for name, digest in model["anchors"].items():
            self.assertEqual(digest, known["artifacts"][name])


if __name__ == "__main__":
    unittest.main()
