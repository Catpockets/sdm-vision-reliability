from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_pathmnist_live import MODES, TRACK, expected_routes, measure


class PathMNISTLiveTests(unittest.TestCase):
    def test_expected_routes_join_patches_and_preserve_actual_fallback_calls(self):
        compact = {
            "dataset_indices": np.array([20, 10]),
            "fine_labels": np.array([7, 1]),
            "predictions": np.array([7, 2]),
            f"{TRACK}_sdm_local_min10_admitted": np.array([True, False]),
            f"{TRACK}_temperature_matched_min10_admitted": np.array([False, True]),
        }
        standard = {
            "dataset_indices": np.array([10, 20]),
            "fine_labels": np.array([1, 7]),
            "predictions": np.array([1, 7]),
        }
        expected = expected_routes(compact, standard, np.array([10, 20]))
        np.testing.assert_array_equal(expected["sdm"][0], [1, 7])
        np.testing.assert_array_equal(expected["sdm"][1], [True, False])
        np.testing.assert_array_equal(expected["temperature"][0], [2, 7])
        np.testing.assert_array_equal(expected["temperature"][1], [False, True])
        standard["fine_labels"][0] = 4
        with self.assertRaisesRegex(ValueError, "Saved labels differ"):
            expected_routes(compact, standard, np.array([10, 20]))

    def test_measure_rotates_modes_and_rejects_wrong_branch_even_if_label_matches(self):
        expected = {mode: (np.array([2, 3]), np.array([False, True])) for mode in MODES}
        calls = []

        def serve(image, mode):
            calls.append(mode)
            return int(image), image == 3

        rows = measure(serve, [2, 3], [10, 20], expected, 2)
        self.assertEqual(len(rows), 16)
        self.assertEqual(calls[:8], list(MODES + MODES[1:] + MODES[:1]))
        self.assertEqual({row["dataset_index"] for row in rows}, {10, 20})
        with self.assertRaisesRegex(ValueError, "Live parity failed"):
            measure(lambda image, mode: (int(image), True), [2, 3], [10, 20], expected, 1)


if __name__ == "__main__":
    unittest.main()
