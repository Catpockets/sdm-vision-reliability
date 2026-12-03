from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cifar_margin_guard import fit_guard, guarded_admissions, logit_margin


class MarginGuardTests(unittest.TestCase):
    def test_margin_uses_largest_two_logits_and_preserves_tied_winners(self):
        np.testing.assert_array_equal(logit_margin(np.array([[2., 5., 4.], [7., 7., 2.]])), [1., 0.])

    def test_per_class_fit_counts_only_admissions_and_keeps_boundary_ties_whole(self):
        predictions = np.array([0, 0, 0, 0, 0, 1, 1])
        admitted = np.array([True, True, True, True, False, True, True])
        scores = np.array([9., 8., 8., 8., 99., 3., 2.])
        cutoffs, counts = fit_guard(predictions, admitted, scores, 3, 75)
        self.assertEqual(counts, [3, 2, 0])
        self.assertEqual(cutoffs, [8., 2., None])
        np.testing.assert_array_equal(
            guarded_admissions(np.array([0, 0, 1, 2]), np.array([True, False, True, True]),
                               np.array([8., 100., 1., 100.]), cutoffs),
            [True, False, False, False],
        )
