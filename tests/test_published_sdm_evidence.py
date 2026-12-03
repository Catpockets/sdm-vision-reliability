"""Check the shipped paper evidence without access to the private run inputs."""

from collections import defaultdict
import json
import math
from pathlib import Path
import unittest

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
QUEUE_KEY = ("rate", "policy", "timeout_ms")


class PublishedEvidenceTests(unittest.TestCase):
    def read_evidence(self, name):
        report = json.loads((ASSETS / f"cifar-{name}-evidence.json").read_text())
        self.assertTrue(report["sources"])
        for source in report["sources"].values():
            self.assertRegex(source["sha256"], r"^[0-9a-f]{64}$")
        return report

    def index(self, rows, *fields):
        result = {tuple(row[field] for field in fields): row for row in rows}
        self.assertEqual(len(result), len(rows))
        return result

    def check_counts(self, row):
        requests = row["requests"]
        self.assertGreater(requests, 0)
        self.assertTrue(0 <= row["correct_on_time"] <= row["correct"] <= requests)
        self.assertTrue(0 <= row["fallback_calls"] <= requests)
        if "on_time" in row:
            self.assertTrue(row["correct_on_time"] <= row["on_time"] <= requests)

    def test_paired_queue_summaries_reconcile_with_draws_and_share_model_outcomes(self):
        report = self.read_evidence("paired-queue")
        self.assertEqual(set(report["runs"]), {"original", "lower_load"})
        outcomes = {}
        for name, run in report["runs"].items():
            with self.subTest(run=name):
                draws = self.index(run["draws"], "draw", *QUEUE_KEY)
                outcomes[name] = {
                    key: (row["requests"], row["correct"], row["fallback_calls"]) for key, row in draws.items()
                }
                pooled = self.index(run["pooled"], *QUEUE_KEY)
                self.assertEqual(len(draws), report["matched_streams"])
                self.assertEqual(sum(row["requests"] for row in draws.values()), report["matched_requests_per_run"])
                groups = defaultdict(list)
                for key, row in draws.items():
                    groups[key[1:]].append(row)
                self.assertEqual(groups.keys(), pooled.keys())
                for config, streams in groups.items():
                    self.assertEqual({row["draw"] for row in streams}, set(range(1, 6)))
                    for field in ("requests", "fallback_calls", "correct"):
                        self.assertEqual(sum(row[field] for row in streams), pooled[config][field])
                for row in (*draws.values(), *pooled.values()):
                    for phase in ("latency", "queue", "busy", "fill", "service"):
                        self.assertTrue(0 <= row[f"p50_{phase}_ms"] <= row[f"p95_{phase}_ms"] < math.inf)
                    for phase in ("queue", "busy", "fill", "service"):
                        self.assertLessEqual(row[f"p95_{phase}_ms"], row["p95_latency_ms"])
        if outcomes.keys() == report["runs"].keys():
            self.assertEqual(outcomes["original"], outcomes["lower_load"])

    def test_corruption_counts_and_budgets_reconcile(self):
        report = self.read_evidence("corruption")
        evidence = self.index(report["results"], "corruption", "severity", "method")
        self.assertEqual(len(evidence), 26)
        for key, result in evidence.items():
            with self.subTest(case=key):
                draws = self.index(result["draws"], "draw")
                self.assertEqual(set(draws), {(draw,) for draw in range(1, 6)})
                pooled = result["pooled"]
                for field, value in pooled.items():
                    if field == "expected_random_correct":
                        self.assertAlmostEqual(value, math.fsum(row[field] for row in draws.values()), places=9)
                    else:
                        self.assertEqual(value, sum(row[field] for row in draws.values()), field)
                for row in (*draws.values(), pooled):
                    self.assertTrue(0 <= row["correct"] <= row["label_aware_ceiling_correct"] <= row["examples"])
                    self.assertTrue(0 <= row["expected_random_correct"] <= row["label_aware_ceiling_correct"])
                    self.assertTrue(0 <= row["guard_correct"] <= row["examples"])
                    self.assertTrue(0 <= row["guard_fallback_calls"] <= row["fallback_calls"] <= row["examples"])
                    self.assertLessEqual(row["fallback_calls"] - row["guard_fallback_calls"], row["guard_flagged"])

    def test_reserve_frontiers_reconcile_with_policy_counts(self):
        runs = self.read_evidence("reserve-sweep")["runs"]
        for run, evidence in runs.items():
            conditions = self.index(evidence["conditions"], "arrival_pattern")
            self.assertEqual(set(conditions), {("poisson",), ("periodic",)})
            for (pattern,), condition in conditions.items():
                with self.subTest(run=run, pattern=pattern):
                    policies = self.index(condition["policies"], "policy")
                    self.assertEqual(len(policies), 11)
                    for row in policies.values():
                        self.check_counts(row)
                        self.assertEqual(row["requests"], 480)
                    grouped = defaultdict(list)
                    for (name,), row in policies.items():
                        grouped[row["correct"]].append((row["correct_on_time"], name))
                    frontier, best_on_time = set(), -1
                    for correct in sorted(grouped, reverse=True):
                        highest = max(timely for timely, _ in grouped[correct])
                        if highest > best_on_time:
                            frontier.update(name for timely, name in grouped[correct] if timely == highest)
                            best_on_time = highest
                    self.assertEqual(set(condition["frontier"]), frontier)
                    self.assertEqual(policies[("resnet",)]["fallback_calls"], 0)

    def test_scoring_shortcut_reports_keep_valid_counts_and_named_controls(self):
        for asset in ("expired-score", "eligible-score"):
            report = self.read_evidence(asset)
            with self.subTest(asset=asset):
                live = self.index(report["live"], "run", "rate", "arrival_pattern")
                self.assertEqual(len(live), 6)
                for condition in live.values():
                    policies = self.index(condition["policies"], "policy")
                    self.assertIn(("sdm_cached_budgeted",), policies)
                    for row in policies.values():
                        self.check_counts(row)
                        for field in ("requests_skipping_scores", "ineligible_before_scoring"):
                            if field in row:
                                self.assertTrue(0 <= row[field] <= row["requests"])
                if asset == "expired-score":
                    summary = report["paired_score_cost"]
                    self.assertEqual(sum(row["pairs"] for row in summary), 300)
                    self.check_timings(summary)
                else:
                    timing = report["matched_batch_timings"]
                    self.assertEqual(sum(row["pairs"] for row in timing["arbitrary_mask"]), 300)
                    self.assertEqual(sum(row["pairs"] for row in timing["suffix"]), 600)
                    self.check_timings(timing["arbitrary_mask"] + timing["suffix"])

    def check_timings(self, rows):
        for row in rows:
            self.assertTrue(math.isfinite(row["median_paired_saving_ms"]))
            self.assertTrue(0 <= row["faster_pairs"] <= row["pairs"])


if __name__ == "__main__":
    unittest.main()
