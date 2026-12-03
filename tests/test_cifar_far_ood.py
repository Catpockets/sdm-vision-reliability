from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cifar_far_ood import auc, coverage_controls, read_mask, verify_population


class CIFARFarOODTests(unittest.TestCase):
    def test_auc_ties_receive_half_credit(self):
        self.assertEqual(auc([.5, .9], [.5, .8]), .625)
        self.assertEqual(auc([.5, .5], [.5, .5]), .5)

    def test_integer_budget_reports_whole_and_fractional_boundary_controls(self):
        identity = np.array([.9] * 3 + [.5] * 17)
        ood = np.array([.95, .9, .9, .7])
        first, second, *_ = coverage_controls(identity, ood)
        self.assertEqual((first["id_admitted"], first["ood_admitted"]), (0, 0))
        self.assertEqual((second["id_admitted"], second["ood_admitted"]), (3, 3))
        self.assertEqual(first["randomized_boundary_expected_id_admitted"], 1)
        self.assertAlmostEqual(first["randomized_boundary_expected_ood_admitted"], 1 + 2/3)
        self.assertAlmostEqual(second["randomized_boundary_expected_ood_admitted"], 1 + 4/3)

    def test_rejects_nonboolean_masks_and_mislabeled_svhn_population(self):
        with self.assertRaisesRegex(ValueError, "Invalid score or admission"):
            read_mask({"rule__confidence": np.array([.3]), "rule__admitted": np.array([1])}, "rule", 1)
        clean = {"logits": np.empty((2, 100)), "targets": np.zeros(2, dtype=int)}
        ood = {"logits": np.empty((26032, 100)), "targets": np.zeros(26032, dtype=int)}
        with self.assertRaisesRegex(ValueError, "Expected the full SVHN"):
            verify_population(clean, ood, 2)


if __name__ == "__main__":
    unittest.main()
