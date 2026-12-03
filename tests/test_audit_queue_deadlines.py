from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_queue_deadlines import (
    GUARDED_POLICIES, POLICIES, accuracy_frontiers, compare, guarded_policy_label, pool, summarize,
)


def request(milliseconds, test_id=1, correct=True, fallback=True):
    return {"test_id": test_id, "arrival_ns": 0, "latency_ns": milliseconds * 1_000_000,
            "correct": correct, "fallback": fallback}


class RequestDeadlineTests(unittest.TestCase):
    def test_boundary_and_paired_outcomes(self):
        actual = [request(50), request(51), request(30, correct=False, fallback=False)]
        baseline = [request(51), request(50), request(30)]
        counts = compare(actual, baseline, 50)
        self.assertEqual(counts, {
            "requests": 3, "on_time": 2, "baseline_on_time": 2,
            "only_policy_on_time": 1, "only_baseline_on_time": 1,
            "correct_on_time": 1, "correct": 2, "fallback_calls": 2,
        })

    def test_multi_reserve_report_includes_resnet_and_checks_the_frontier(self):
        methods = ("resnet",) + tuple(guarded_policy_label(method, reserve, True)
                                      for reserve in (10, 30) for method in ("temperature", "sdm_cached"))
        streams = {(policy, 0 if policy == "convnext_immediate" else 10): {0: request(50)}
                   for policy in POLICIES + methods}
        rows = pool(summarize({(1, 180, "poisson"): streams}, 1, [100], reserves=(10, 30), resnet=True))
        self.assertEqual({r["policy"] for r in rows}, set(POLICIES + methods))
        by_policy = {r["policy"]: r for r in rows}
        by_policy["resnet"]["correct"] = 0
        by_policy["resnet"]["correct_on_time"] = 0
        self.assertEqual(set(accuracy_frontiers(rows)[0]["policies"]), set(POLICIES + methods) - {"resnet"})

    def test_deadline_audit_accepts_partial_scoring_as_its_own_policy(self):
        eligible = "sdm_cached_budgeted_eligible_only"
        suffix = "sdm_cached_budgeted_score_suffix"
        methods = POLICIES + GUARDED_POLICIES + (eligible, suffix)
        streams = {(policy, 0 if policy == "convnext_immediate" else 10): {0: request(50)}
                   for policy in methods}
        rows = summarize({(1, 180, "poisson"): streams}, 1, [100], budgeted=True, eligible_only=True, score_suffix=True)
        self.assertEqual({r["policy"] for r in rows}, set(methods))

    def test_deadline_audit_pairs_the_expired_shortcut_with_convnext(self):
        shortcut = "sdm_cached_budgeted_skip_expired"
        methods = POLICIES + GUARDED_POLICIES + (shortcut,)
        streams = {(policy, 0 if policy == "convnext_immediate" else 10): {0: request(50)}
                   for policy in methods}
        rows = summarize({(1, 180, "poisson"): streams}, 1, [100], budgeted=True, skip_expired=True)
        self.assertEqual({r["policy"] for r in rows}, set(methods))
        self.assertEqual(next(r for r in rows if r["policy"] == shortcut)["baseline_on_time"], 1)

    def test_budgeted_report_requires_and_includes_both_variants(self):
        streams = {(policy, 0 if policy == "convnext_immediate" else 10): {0: request(50)}
                   for policy in POLICIES + GUARDED_POLICIES}
        groups = {(1, 180, "poisson"): streams}
        rows = summarize(groups, 1, [100], budgeted=True)
        self.assertEqual({r["policy"] for r in rows}, set(POLICIES + GUARDED_POLICIES))
        with self.assertRaisesRegex(ValueError, "Missing comparable policies"):
            summarize(groups, 1, [100])

    def test_aligned_comparison_pools_draws_and_rejects_mismatched_ids(self):
        streams = {(policy, 0 if policy == "convnext_immediate" else 10): {0: request(50)}
                   for policy in POLICIES}
        groups = {(1, 100, "poisson"): streams, (2, 100, "poisson"): streams}
        rows = summarize(groups, 1, [50])
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["on_time"] == r["correct_on_time"] == r["draws"] == 2 for r in pool(rows)))
        streams["sdm_cached", 10][0]["test_id"] = 2
        with self.assertRaisesRegex(ValueError, "Request alignment mismatch"):
            summarize(groups, 1, [50])


if __name__ == "__main__":
    unittest.main()
