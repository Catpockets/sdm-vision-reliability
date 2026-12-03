"""Exercise the live replay and audit CLI with a deterministic server and clock."""

from collections import defaultdict
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_queue_deadlines as audit
import benchmark_streaming_cascade as streaming


class FixtureWorker:
    def __init__(self):
        self.now = 0

    def clock(self):
        return self.now

    def wait(self, target):
        self.now = max(self.now, target)

    def advance(self, milliseconds):
        self.now += milliseconds * 1_000_000

    def route(self, pixels, method, allow_fallback=None, should_skip_scores=None, score_candidates=None,
              *, use_score_slice=False):
        primary = (pixels % 2).copy()
        alternate = np.ones(len(pixels), dtype=int) * 3
        if method == "convnext":
            self.advance(35)
            return alternate, np.ones(len(pixels), dtype=bool)
        self.advance(20)
        delegated = np.zeros(len(pixels), dtype=bool)
        if method == "resnet" or (should_skip_scores is not None and should_skip_scores()):
            return primary, delegated

        candidates = np.ones(len(pixels), dtype=bool) if score_candidates is None else score_candidates()
        if candidates.any():
            self.advance(7)
            delegated = candidates & ((pixels % 3) != 0)
            if allow_fallback is not None:
                delegated &= allow_fallback()
        if delegated.any():
            self.advance(8)
            primary[delegated] = alternate[delegated]
        return primary, delegated


def samples(count, draw):
    pixels = np.arange(count)
    ids = pixels + draw * 100
    primary = pixels % 2
    masks = {"convnext": np.ones(count, dtype=bool)}
    masks["temperature"] = masks["sdm_cached"] = pixels % 3 != 0
    predictions = {method: np.where(mask, 3, primary) for method, mask in masks.items()}
    predictions["resnet"] = primary
    return pixels, ids, np.where(pixels % 2, 3, primary), masks, predictions


class StreamingCLITests(unittest.TestCase):
    def replay(self, output, extra):
        worker = FixtureWorker()
        actual_replay = streaming.replay_stream
        argv = [
            "benchmark_streaming_cascade.py", "--subsets", "unused", "--routing", "unused",
            "--convnext-checkpoint", "unused", "--data", "unused", "--routing-sha256", "fixture",
            "--output", str(output), "--samples", "12", "--batch-cap", "4", "--rates", "180",
            "--wait-ms", "10", *extra,
        ]
        budgets = {str(draw): {} for draw in range(1, 6)}
        with (
            patch.object(sys, "argv", argv),
            patch.object(streaming, "load_benchmark_inputs", return_value=(
                {}, {"calibration_budgets": budgets}, None, None, "fixture",
            )),
            patch.object(streaming, "prepare_routes", return_value=worker.route),
            patch.object(streaming, "load_draw_sample", side_effect=lambda args, data, draw: samples(args.samples, draw)),
            patch.object(streaming, "synchronize"),
            patch.object(streaming.torch, "set_num_threads"),
            patch.object(streaming, "perf_counter_ns", worker.clock),
            patch.object(streaming, "replay_stream", side_effect=lambda *args, **kwargs:
                         actual_replay(*args, clock=worker.clock, wait=worker.wait, **kwargs)),
            redirect_stdout(StringIO()),
        ):
            streaming.main()
        report = json.loads((output / "streaming.json").read_text())
        with (output / "requests.csv").open() as stream:
            requests = list(csv.DictReader(stream))
        return report, requests

    def audit(self, directory, path):
        argv = ["audit_queue_deadlines.py", "--run", str(directory), "--output", str(path), "--deadlines-ms", "60"]
        with patch.object(sys, "argv", argv):
            audit.main()
        return json.loads(path.read_text())

    def test_default_cli_round_trip_preserves_plain_schema(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            report, rows = self.replay(root / "default", [])
            self.assertEqual(len(rows), 240)
            self.assertEqual(len(report["streams"]), 20)
            self.assertNotIn("score_decision_age_ns", rows[0])
            self.assertNotIn("arrival_pattern", rows[0])
            self.assertTrue(all(r["routing_disagreement"] == r["prediction_disagreement"] == "0" for r in rows))
            receipt = self.audit(root / "default", root / "audit.json")
            self.assertEqual(len(receipt["pooled"]), 4)
            self.assertNotIn("accuracy_frontiers", receipt)

    def test_all_comparisons_emit_auditable_records_and_reject_bad_alignment(self):
        extra = [
            "--compare-periodic-arrivals", "--include-resnet-only", "--response-deadline-ms", "60",
            "--fallback-reserve-ms", "10", "30", "--compare-skip-expired", "--compare-score-eligible",
            "--compare-score-suffix",
        ]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "combined"
            report, rows = self.replay(directory, extra)
            self.assertEqual(len(report["streams"]), 150)
            self.assertEqual(len(rows), 1800)
            self.assertTrue(all(r["routing_disagreement"] == r["prediction_disagreement"] == "0" for r in rows))
            self.assertTrue(any(r["routing_score_skipped"] == "1" for r in rows))
            self.assertTrue(any(r["ineligible_before_scoring"] == "1" for r in rows))
            self.assertTrue(any(r["withheld_fallback"] == "1" for r in rows))
            self.assertTrue(any(r["fallback"] == "1" for r in rows if r["policy"].endswith("_score_suffix")))

            by_batch = defaultdict(list)
            for row in rows:
                if row["policy"].endswith("_score_suffix"):
                    key = tuple(row[field] for field in ("draw", "arrival_pattern", "policy", "start_ns"))
                    by_batch[key].append(int(row["ineligible_before_scoring"]))
            self.assertTrue(any(0 < sum(flags) < len(flags) for flags in by_batch.values()))

            receipt = self.audit(directory, root / "audit.json")
            self.assertEqual(len(receipt["accuracy_frontiers"]), 2)
            by_policy = {(r["arrival_pattern"], r["policy"]): r for r in receipt["pooled"]}
            for summary in report["summary"]:
                audited = by_policy[summary["arrival_pattern"], summary["policy"]]
                self.assertEqual(audited["correct_on_time"], summary["correct_on_time"])
                self.assertEqual(audited["on_time"], summary["on_time"])
                self.assertEqual(audited["fallback_calls"], round(summary["fallback_fraction"] * summary["requests"]))

            rows[0]["test_id"] = "-1"
            with (directory / "requests.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "Request alignment mismatch"):
                self.audit(directory, root / "invalid.json")
            self.assertFalse((root / "invalid.json").exists())


if __name__ == "__main__":
    unittest.main()
