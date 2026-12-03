import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_streaming_cascade import (
    arrival_trace, next_dispatch, paired_arrival_traces, remaining_budget, replay_stream, stream_configs,
)


class QueueTests(unittest.TestCase):
    def test_dispatch_when_full_or_oldest_times_out(self):
        arrivals = np.array([0, 3, 8, 14, 15])
        self.assertEqual(next_dispatch(arrivals, 0, 0, 3, 12), 8)
        self.assertEqual(next_dispatch(arrivals, 0, 0, 3, 7), 7)
        self.assertEqual(next_dispatch(arrivals, 0, 10, 3, 7), 10)
        self.assertEqual(next_dispatch(arrivals, 4, 17, 3, 7), 22)
        self.assertEqual(next_dispatch(arrivals, 3, 17, 1, 0), 17)

    def test_busy_and_fill_wait_reconcile_with_actual_dispatch(self):
        now = 100

        def clock():
            return now

        def wait(target):
            nonlocal now
            now = max(now, target)

        def infer(selection):
            nonlocal now
            now += 10
            indices = np.arange(selection.start, selection.stop)
            return indices, indices < 2

        rows = list(replay_stream(np.array([0, 3, 8, 14, 15]), 3, 7, infer, clock=clock, wait=wait))
        self.assertEqual([row["start_ns"] for row in rows], [7, 7, 17, 17, 17])
        self.assertEqual([row["busy_ns"] for row in rows], [0, 0, 9, 3, 2])
        self.assertEqual([row["fill_ns"] for row in rows], [7, 4, 0, 0, 0])
        self.assertEqual([row["done_ns"] for row in rows], [17, 17, 27, 27, 27])
        self.assertEqual([row["prediction"] for row in rows], [0, 1, 2, 3, 4])
        for row in rows:
            self.assertEqual(row["start_ns"] - row["arrival_ns"], row["busy_ns"] + row["fill_ns"])

    def test_suffix_is_a_separate_guarded_sdm_config(self):
        configs = stream_configs(8, [10], [30], True, eligible_only=True, score_suffix=True)
        self.assertIn(("sdm_cached_budgeted_eligible_only", "sdm_cached", 8, 10, 30), configs)
        self.assertIn(("sdm_cached_budgeted_score_suffix", "sdm_cached", 8, 10, 30), configs)

    def test_eligible_only_adds_one_config_per_guarded_cached_sdm_reserve(self):
        configs = stream_configs(8, [10], [30, 50], True, skip_expired=True, eligible_only=True)
        variants = [spec for spec in configs if spec[0].endswith("_eligible_only")]
        self.assertEqual(variants, [
            ("sdm_cached_budgeted_30ms_eligible_only", "sdm_cached", 8, 10, 30),
            ("sdm_cached_budgeted_50ms_eligible_only", "sdm_cached", 8, 10, 50),
        ])

    def test_expired_shortcut_compares_only_the_guarded_cached_sdm_path(self):
        normal = stream_configs(8, [10], [30], True)
        expanded = stream_configs(8, [10], [30], True, skip_expired=True)
        self.assertEqual(expanded[:-1], normal)
        self.assertEqual(expanded[-1], ("sdm_cached_budgeted_skip_expired", "sdm_cached", 8, 10, 30))

    def test_reserve_sweep_configs_preserve_single_reserve_labels(self):
        legacy = stream_configs(8, [10], [30], False)
        self.assertIn(("sdm_cached_budgeted", "sdm_cached", 8, 10, 30), legacy)
        sweep = stream_configs(8, [10], [10, 30, 50], True)
        self.assertEqual(len(sweep), 11)
        self.assertIn(("resnet", "resnet", 8, 10, None), sweep)
        self.assertIn(("sdm_cached_budgeted_50ms", "sdm_cached", 8, 10, 50), sweep)

    def test_budget_uses_each_requests_arrival_and_includes_the_boundary(self):
        decision = 100_000_000
        arrivals = np.array([20_000_000, 30_000_000, 40_000_000])
        np.testing.assert_array_equal(remaining_budget(decision, arrivals, 100, 30), [False, True, True])

    def test_live_callback_gets_absolute_arrivals_for_its_batch(self):
        now = 100
        received = []

        def clock():
            return now

        def wait(target):
            nonlocal now
            now = max(now, target)

        def infer(selection, arrivals):
            received.append(arrivals.tolist())
            return np.arange(selection.start, selection.stop), np.zeros(len(arrivals), dtype=bool)

        list(replay_stream(np.array([0, 3, 8]), 2, 4, infer, clock=clock, wait=wait, with_arrivals=True))
        self.assertEqual(received, [[100, 103], [108]])

    def test_paired_arrivals_keep_duration_and_change_spacing(self):
        traces = paired_arrival_traces(128, 180, [42, 1, 180])
        periodic = traces["periodic"]
        poisson = traces["poisson"]
        self.assertEqual(len(periodic), 128)
        self.assertEqual(poisson[0], periodic[0])
        self.assertEqual(poisson[-1], periodic[-1])
        self.assertEqual(periodic[-1], round(127 * 1e9 / 180))
        self.assertTrue(np.all(np.diff(poisson) > 0))
        self.assertLessEqual(np.ptp(np.diff(periodic)), 1)
        self.assertGreater(np.ptp(np.diff(poisson)), 1)

    def test_arrival_trace_is_seeded_and_strictly_increasing(self):
        a = arrival_trace(192, 100, [42, 1, 100])
        b = arrival_trace(192, 100, [42, 2, 100])
        np.testing.assert_array_equal(a, arrival_trace(192, 100, [42, 1, 100]))
        self.assertEqual(a[0], 0)
        self.assertTrue(np.all(np.diff(a) > 0))
        self.assertFalse(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
