from pathlib import Path
from queue import Queue
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_pathmnist_arrivals import collect_batch, play_stream, summarize


class PathMNISTArrivalTests(unittest.TestCase):
    def test_expired_batch_drains_queued_work_within_cap(self):
        pending = Queue()
        first = (0, 0, 0)
        for position in range(1, 4):
            pending.put((position, position, position))
        members = collect_batch(pending, first, 3, wait_ns=1, clock=lambda: 100)
        self.assertEqual([m[0] for m in members], [0, 1, 2])
        self.assertEqual(pending.get_nowait()[0], 3)
        self.assertEqual(collect_batch(pending, first, 3, wait_ns=1, clock=lambda: 100), [first])

    def test_real_producer_preserves_order_and_returns_timing_components(self):
        offsets = np.array([0, 100_000, 200_000, 300_000, 400_000])
        rows = play_stream(offsets, cap=2, wait_ns=200_000,
                           infer=lambda ids: (ids + 3, ids % 2 == 0))
        self.assertEqual([r["prediction"] for r in rows], [3, 4, 5, 6, 7])
        self.assertEqual([r["planned_ns"] for r in rows], list(offsets))
        self.assertEqual(sum(r["standard_called"] for r in rows), 3)
        for row in rows:
            self.assertIn(row["batch_size"], (1, 2))
            self.assertLessEqual(row["planned_ns"], row["arrival_ns"])
            self.assertLessEqual(row["arrival_ns"], row["start_ns"])
            self.assertLessEqual(row["start_ns"], row["done_ns"])
            self.assertEqual(row["start_ns"] - row["arrival_ns"], row["busy_ns"] + row["fill_ns"])
        report = summarize(rows)
        self.assertEqual(report["standard_calls"], 3)
        self.assertGreaterEqual(report["p95_from_planned_ms"], report["p95_ms"])


if __name__ == "__main__":
    unittest.main()
