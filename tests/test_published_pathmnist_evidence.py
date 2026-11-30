import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_pathmnist_paper_evidence import ASSETS, cascades, collect, read_rows, single_request


class PublishedPathMNISTTests(unittest.TestCase):
    def test_rebuilds_published_evidence_and_reconciles_headline_counts(self):
        evidence = collect(ASSETS)
        published = json.loads((ASSETS.parent / "pathmnist-paper-evidence.json").read_text())
        self.assertEqual(evidence, published)
        calibration = evidence["calibration"]
        self.assertEqual((calibration["target_increased"], calibration["target_decreased"]), (21, 15))
        cascade = evidence["cascade"]
        self.assertEqual(cascade["sdm_vs_matched_temperature"], {"wins": 13, "ties": 94, "losses": 1})
        self.assertEqual(len(cascade["same_seed_sdm"]), 36)
        self.assertTrue(all(row["net_correct_vs_compact"] < 0 for row in cascade["same_seed_sdm"]))

    def test_rejects_a_changed_cascade_accuracy_or_raw_timing(self):
        rows = read_rows(ASSETS / "compact-cascade.csv")
        rows[2]["correct"] = str(int(rows[2]["correct"]) + 1)
        with self.assertRaisesRegex(ValueError, "Unreconciled accuracy"):
            cascades(rows)

        raw = read_rows(ASSETS / "live-single-mps.csv.gz")
        receipt = json.loads((ASSETS / "live-single-mps.json").read_text())
        raw[0]["latency_ns"] = str(int(raw[0]["latency_ns"]) + 1_000_000)
        with self.assertRaisesRegex(ValueError, "Timing receipt disagrees"):
            single_request(raw, receipt)


if __name__ == "__main__":
    unittest.main()
