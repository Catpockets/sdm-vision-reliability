from itertools import combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_fallback_allocation import audit, audit_group, budget_bounds


class FallbackAllocationTests(unittest.TestCase):
    def test_budget_matches_exhaustive_assignments_including_forced_regressions(self):
        primary = [True, False, True, False, True]
        fallback = [False, True, True, False, False]
        for count in range(len(primary) + 1):
            outcomes = []
            for calls in combinations(range(len(primary)), count):
                outcomes.append(sum(fallback[i] if i in calls else primary[i] for i in range(len(primary))))
            random, ceiling = budget_bounds(len(primary), sum(primary), 1, 2, count)
            self.assertAlmostEqual(random, sum(outcomes) / len(outcomes))
            self.assertEqual(ceiling, max(outcomes))

    def test_audit_exposes_selected_switches_and_rejects_impossible_counts(self):
        base = {"draw": 1, "corruption": "clean", "severity": 0, "examples": 5}
        primary = dict(base, track="all", method="resnet_only", correct=3, fallback_calls=0,
                       losses_vs_fallback_only=1, gains_vs_fallback_only=2)
        fallback = dict(base, track="all", method="convnext_only", correct=2, fallback_calls=5)
        policy = dict(base, track="standard", method="sdm_shared", correct=4, fallback_calls=2,
                      losses_vs_fallback_only=0, gains_vs_fallback_only=2)
        rows, frontier = audit([{"rows": [primary, fallback, policy]}, {"rows": [primary, fallback, policy]}])
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["convnext_rescues_selected"], rows[0]["convnext_regressions_selected"]), (1, 0))
        self.assertEqual(rows[0]["headroom_correct"], 0)
        self.assertEqual([frontier[0]["oracle_correct_at_budget"], frontier[-1]["oracle_correct_at_budget"]], [3, 2])
        bad = dict(policy, fallback_calls=0)
        with self.assertRaisesRegex(ValueError, "Inconsistent allocation counts"):
            audit_group((1, "clean", 0), [primary, fallback, bad])
        with self.assertRaisesRegex(ValueError, "Conflicting overlapping results"):
            audit([{"rows": [policy]}, {"rows": [bad]}])


if __name__ == "__main__":
    unittest.main()
