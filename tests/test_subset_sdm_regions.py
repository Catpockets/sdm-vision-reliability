import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_subset_sdm_regions import cutoff_candidates, diagnose_track
from shift_metrics import metric_functions


class RegionAuditTests(unittest.TestCase):
    def setUp(self):
        self.namespace = metric_functions()
        self.probabilities = np.array([[.98, .02], [.50, .50], [.01, .99]], dtype=np.float32)
        self.q_prime = np.array([1, 1, 2], dtype=np.float32)
        self.labels = np.array([0, 1, 1])

    def test_ties_and_failure_types(self):
        candidates = list(cutoff_candidates(
            self.probabilities, self.q_prime, self.labels, .95, self.namespace["upstream_empirical_quantile"]
        ))
        self.assertEqual([row["retained"] for row in candidates], [3, 1])
        self.assertEqual([r["status"] for r in candidates[0]["classes"]], ["pass", "low_score"])
        self.assertEqual([r["status"] for r in candidates[1]["classes"]], ["missing_support", "pass"])
        self.assertIsNone(candidates[1]["classes"][0]["lower_tail_score"])

    def policy(self, probabilities, q_prime):
        return {
            "cdfs": [np.array([2.]), np.array([2.])],
            "calibration_signals": {"distance": np.ones(3), "q": q_prime,
                                    "probabilities": probabilities, "q_prime": q_prime},
            "region": self.namespace["fit_high_reliability_region"](probabilities, q_prime, self.labels, alpha=.95),
        }

    def test_each_class_can_pass_without_a_shared_cutoff(self):
        result, _ = diagnose_track(
            self.namespace, self.policy(self.probabilities, self.q_prime), self.labels, self.probabilities.argmax(1), ["first", "second"]
        )
        self.assertFalse(result["region_found"])
        self.assertEqual(result["most_passing_classes"], 1)
        self.assertEqual([r["passing_cutoffs"] for r in result["classes"]], [1, 1])
        self.assertEqual(result["best_joint_floor"]["score"], .5)
        self.assertEqual(result["best_joint_floor"]["limiting_classes"], ["second"])
        self.assertEqual(result["best_joint_floor"]["details"], [
            {"class": "second", "retained": 2, "below_alpha": 1, "classifier_errors": {"first": 1}},
        ])
        self.assertEqual(result["last_cutoff_with_all_classes"], 1.)
        self.assertEqual(result["first_cutoff_after_losing_support"], {"cutoff": 2., "missing_classes": ["first"]})

    def test_accepts_first_feasible_cutoff_at_boundary(self):
        probabilities = self.probabilities.copy()
        probabilities[1] = [.05, .95]
        result, _ = diagnose_track(
            self.namespace, self.policy(probabilities, self.q_prime), self.labels, probabilities.argmax(1), ["first", "second"]
        )
        self.assertTrue(result["region_found"])
        self.assertEqual(result["diagnostic_cutoff"], 1.)
        self.assertEqual(result["most_passing_classes"], 2)

    def test_reports_undefined_cutoff_when_similarity_is_zero(self):
        result, candidates = diagnose_track(
            self.namespace, self.policy(self.probabilities, np.zeros(3)), self.labels, self.probabilities.argmax(1), ["first", "second"]
        )
        self.assertEqual(candidates, [])
        self.assertIsNone(result["diagnostic_cutoff"])
        self.assertIsNone(result["best_joint_floor"])


if __name__ == "__main__":
    unittest.main()
