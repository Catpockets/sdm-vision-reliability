from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_archived_calibration_draws import verify_original


class ArchivedCalibrationDrawTests(unittest.TestCase):
    def test_verifies_both_original_calibrations_and_rejects_changed_class_rule(self):
        empty = {"admitted": 0, "correct_admitted": 0}
        selection = {"admitted": 2, "correct_admitted": 2}
        gate = {"q_prime_min": 4., "score_min": .97, "calibration_support": 20}
        matched = {"expected_errors": 1., "min_errors": 1, "max_errors": 1}
        observed = {
            "test_sdm": empty,
            "class_specific_selection": {
                "gates": {"0": gate}, "calibration_admitted": 1, "test_sdm": selection,
                "test_frozen_temperature": empty, "test_exact_count_temperature": matched,
            },
        }
        expected = {
            "supported_classes": {"class A": gate}, "calibration_admissions": {"admitted": 1},
            "test_sdm": selection, "test_frozen_temperature": empty, "test_exact_count_temperature": matched,
        }
        tracks = ("standard_25", "enlarged_100")
        shared = {"dataset": "fashion_mnist", "matched_selection": {track: {"test_sdm": empty} for track in tracks}}
        local = {"tracks": {track: expected for track in tracks}}
        calibration = {"targets": np.array([0, 1, 0])}

        with patch("audit_archived_calibration_draws.evaluate_draw", return_value=(observed, None)) as replay:
            verify_original({}, calibration, {}, np.array([2]), ["class A", "class B"], shared, local)
            np.testing.assert_array_equal(replay.call_args_list[0].args[3], [2])
            np.testing.assert_array_equal(replay.call_args_list[1].args[3], [0, 1, 2])
            local["tracks"]["enlarged_100"] = {**expected, "supported_classes": {}}
            with self.assertRaisesRegex(ValueError, "enlarged_100 admissions or class gates changed"):
                verify_original({}, calibration, {}, np.array([2]), ["class A", "class B"], shared, local)
