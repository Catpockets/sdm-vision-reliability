from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cifar_backbone_agreement import compare_agreement


class BackboneAgreementTests(unittest.TestCase):
    def test_agreement_filters_original_predictions_at_matched_class_counts(self):
        result = compare_agreement(
            labels=np.array([0, 1, 1, 2, 2, 0]),
            predictions=np.array([0, 0, 0, 2, 1, 0]),
            resnet=np.array([0, 1, 0, 1, 2, 0]),
            admitted=np.array([True, True, True, True, True, False]),
            confidence=np.array([.8, .9, .9, .9, .9, 1.]),
            superclass_by_class=np.array([0, 0, 1]),
        )
        self.assertEqual(result["baseline"], {"admitted": 5, "correct_admitted": 2})
        self.assertEqual(result["fine_agreement"], {
            "admitted": 2, "correct_admitted": 1,
            "matched_sdm_confidence_errors": {"expected_errors": 2., "min_errors": 2, "max_errors": 2},
        })
        self.assertEqual(result["superclass_agreement"], {
            "admitted": 3, "correct_admitted": 1,
            "matched_sdm_confidence_errors": {"expected_errors": 2., "min_errors": 2, "max_errors": 2},
        })
        self.assertEqual(result["both_backbones_wrong"], 1)

    def test_empty_baseline_keeps_both_tracks_empty(self):
        result = compare_agreement(
            np.array([0]), np.array([0]), np.array([0]), np.array([False]), np.array([1.]), np.array([0])
        )
        for name in ("fine_agreement", "superclass_agreement"):
            self.assertEqual(result[name]["admitted"], 0)
            self.assertEqual(result[name]["matched_sdm_confidence_errors"]["expected_errors"], 0)
