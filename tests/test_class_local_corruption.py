from pathlib import Path
from types import SimpleNamespace
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_class_local_corruption import PANELS, admission_routes, corruption_images, frozen_conditions


class ClassLocalCorruptionTests(unittest.TestCase):
    def test_frozen_panels_round_trip_and_require_the_clean_replay(self):
        for panel in PANELS.values():
            frozen = json.loads(json.dumps({"conditions": panel}))
            self.assertEqual(frozen_conditions(frozen), panel)
        with self.assertRaisesRegex(ValueError, "frozen corruption panel"):
            frozen_conditions({"conditions": PANELS["transfer"][1:]})

    def test_corruption_selects_original_ids_at_severity_offset_and_checks_labels(self):
        images = np.arange(12).reshape(6, 2)
        clean_labels = np.array([8, 3, 9])
        source = SimpleNamespace(images=images, labels=clean_labels, offset=3)
        with patch("evaluate_class_local_corruption.CorruptionSlice", return_value=source) as load:
            selected = corruption_images(Path("data"), "motion_blur", 3, np.array([2, 0]), clean_labels)
            load.assert_called_with(Path("data"), "motion_blur", 3, transform=None)
            np.testing.assert_array_equal(selected, images[[5, 3]])
            with self.assertRaisesRegex(ValueError, "label ordering"):
                corruption_images(Path("data"), "motion_blur", 3, np.array([0]), clean_labels[::-1])

    def test_shifted_scores_use_frozen_thresholds_for_the_predicted_class(self):
        scores = {
            "standard_sdm_identity_admitted": np.array([False, False, False]),
            "standard_temperature_admitted": np.array([True, False, False]),
            "standard_q_prime": np.array([1.0, 0.2, 1.0]),
            "standard_sdm_identity_confidence": np.array([0.98, 0.99, 0.99]),
            "standard_temperature_confidence": np.array([0.93, 0.96, 0.98]),
        }
        frozen = {
            "tracks": {"standard": {
                "sdm_local_min1": [{"q_prime_min": 0.5, "score_min": 0.95}, None],
                "sdm_local_min20": [None, None],
            }},
            "matched_temperature": {"standard": {
                "temperature_matched_min1": [{"threshold": 0.95}, {"threshold": 0.97}],
                "temperature_matched_min20": [{"threshold": None}, {"threshold": None}],
            }},
        }
        routes = admission_routes(scores, np.array([0, 0, 1]), "standard", frozen)
        self.assertEqual(len(routes), 7)
        np.testing.assert_array_equal(routes["sdm_local_min1"], [True, False, False])
        np.testing.assert_array_equal(routes["temperature_matched_min1"], [False, True, True])
        self.assertFalse(routes["sdm_local_min20"].any())
        self.assertFalse(routes["temperature_matched_min20"].any())


if __name__ == "__main__":
    unittest.main()
