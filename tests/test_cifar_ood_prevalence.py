from fractions import Fraction
import sys
from pathlib import Path
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_cifar_ood_prevalence import ASSETS, TARGET, audit, prevalence_limit


class CIFAROODPrevalenceTests(unittest.TestCase):
    def test_boundary_meets_target_and_higher_prevalence_misses(self):
        limit = prevalence_limit(100, 50, 49, 200, 20)

        def precision(ood_share):
            return (1 - ood_share) * Fraction(49, 100) / (
                (1 - ood_share) * Fraction(50, 100) + ood_share * Fraction(20, 200)
            )

        self.assertEqual(precision(limit), TARGET)
        self.assertLess(precision(limit + Fraction(1, 100)), TARGET)

    def test_zero_admissions_and_insufficient_clean_precision(self):
        self.assertIsNone(prevalence_limit(100, 0, 0, 100, 0))
        self.assertIsNone(prevalence_limit(100, 50, 47, 100, 1))
        self.assertEqual(prevalence_limit(100, 20, 19, 100, 1), 0)
        self.assertEqual(prevalence_limit(100, 20, 19, 100, 0), 1)
        with self.assertRaises(ValueError):
            prevalence_limit(100, 50, 49, 200, 201)

    def test_audits_use_screened_cifar10_denominator(self):
        rows = {label: limits for label, _, limits in audit(ASSETS)}
        headroom = Fraction(3669, 200000)
        self.assertEqual(rows['Class-specific SDM'][0], headroom / (headroom + TARGET * Fraction(277, 9998)))
