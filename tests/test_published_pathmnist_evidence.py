import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_pathmnist_paper_evidence import ASSETS, cascades, collect, queued, read_rows, single_request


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
        bursts = evidence["burst_fill"]
        self.assertEqual((bursts["n_patches"], len(bursts["streams"])), (128, 144))
        high_rate = {row["mode"]: row for row in bursts["streams"]
                     if (row["rate"], row["burst_size"], row["batch_cap"], row["repeat"]) == (750, 8, 8, 3)}
        self.assertLess(high_rate["temperature"]["p95_ms"], high_rate["sdm"]["p95_ms"])
        self.assertEqual(high_rate["temperature"]["completed_by_ms"], {"50": 3, "100": 16})
        self.assertEqual(high_rate["sdm"]["completed_by_ms"], {"50": 24, "100": 56})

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

    def test_rejects_changed_burst_schedule_and_missing_stream(self):
        raw = read_rows(ASSETS / "burst-fill-mps.csv.gz")
        receipt = json.loads((ASSETS / "burst-fill-mps.json").read_text())
        raw[1]["planned_ns"] = str(int(raw[1]["planned_ns"]) - 1)
        with self.assertRaisesRegex(ValueError, "Unexpected planned burst schedule"):
            queued(raw, receipt)
        first_stream = receipt["streams"].pop(0)
        fields = ("rate", "batch_cap", "mode", "repeat", "burst_size")
        raw = [row for row in raw if any(row[field] != str(first_stream[field]) for field in fields)]
        with self.assertRaisesRegex(ValueError, "Incomplete queued stream matrix"):
            queued(raw, receipt)


if __name__ == "__main__":
    unittest.main()
