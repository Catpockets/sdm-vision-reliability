"""Measure live PathMNIST service with independently arriving single-patch requests."""

import argparse
import csv
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import perf_counter_ns, time_ns

import numpy as np
import torch

from benchmark_pathmnist_live import MODES, prepare

SCHEDULE_SEED = 7801
BURST_PEAK_MULTIPLIER = 4


def arrival_offsets(count, rate, burst_size):
    """Schedule one-by-one arrivals with the requested mean rate over each cycle."""
    cycles, positions = np.divmod(np.arange(count), burst_size)
    cycle_position = cycles * burst_size + positions / BURST_PEAK_MULTIPLIER
    return np.rint(cycle_position * (1e9 / rate)).astype(np.int64)


def collect_batch(queue, first, cap, wait_ns, clock=perf_counter_ns):
    members = [first]
    deadline = first[2] + wait_ns
    for _ in range(cap - 1):
        try:
            members.append(queue.get(timeout=max(0, deadline - clock()) / 1e9))
        except Empty:
            break
    return members


def play_stream(offsets, cap, wait_ns, infer):
    queue, stopped = Queue(), Event()
    epoch = perf_counter_ns()

    def produce():
        for position, offset in enumerate(offsets):
            planned = epoch + int(offset)
            delay = max(0, planned - perf_counter_ns()) / 1e9
            if stopped.wait(delay):
                return
            queue.put((position, planned, perf_counter_ns()))

    feeder = Thread(target=produce, name="pathmnist-arrivals")
    feeder.start()
    rows = []
    previous_done = epoch
    try:
        while len(rows) < len(offsets):
            members = collect_batch(queue, queue.get(), cap, wait_ns)
            positions = np.array([member[0] for member in members])
            started = perf_counter_ns()
            predictions, fallbacks = infer(positions)
            done = perf_counter_ns()
            for (position, planned, arrived), prediction, fallback in zip(members, predictions, fallbacks, strict=True):
                rows.append({
                    "position": position, "planned_ns": planned - epoch, "arrival_ns": arrived - epoch,
                    "start_ns": started - epoch, "done_ns": done - epoch,
                    "busy_ns": max(0, previous_done - arrived),
                    "fill_ns": started - max(arrived, previous_done),
                    "batch_size": len(members), "prediction": int(prediction), "standard_called": bool(fallback),
                })
            previous_done = done
    finally:
        stopped.set()
        feeder.join()
    return rows


def summarize(rows):
    starts = np.array([r["start_ns"] for r in rows])
    arrivals = np.array([r["arrival_ns"] for r in rows])
    done = np.array([r["done_ns"] for r in rows])
    planned = np.array([r["planned_ns"] for r in rows])
    size = np.array([r["batch_size"] for r in rows])
    return {
        "p50_ms": float(np.median(done - arrivals) / 1e6),
        "p95_ms": float(np.quantile(done - arrivals, .95) / 1e6),
        "p95_from_planned_ms": float(np.quantile(done - planned, .95) / 1e6),
        "p95_arrival_slip_ms": float(np.quantile(arrivals - planned, .95) / 1e6),
        "p95_queue_ms": float(np.quantile(starts - arrivals, .95) / 1e6),
        "p95_busy_ms": float(np.quantile([r["busy_ns"] for r in rows], .95) / 1e6),
        "p95_fill_ms": float(np.quantile([r["fill_ns"] for r in rows], .95) / 1e6),
        "p95_last_quarter_ms": float(np.quantile((done - arrivals)[len(rows)*3//4:], .95) / 1e6),
        "p95_service_ms": float(np.quantile(done - starts, .95) / 1e6),
        "max_service_ms": float((done - starts).max() / 1e6),
        "max_arrival_slip_ms": float((arrivals - planned).max() / 1e6),
        "mean_dispatch_batch_size": float(len(rows) / (1 / size).sum()),
        "standard_calls": sum(r["standard_called"] for r in rows),
    }


def run(data, runs, output, device, count, repeats, rates, burst_sizes=(1,)):
    if count < 8 or repeats < 1 or not rates or min(rates) <= 0 or len(set(rates)) != len(rates):
        raise ValueError("Expected at least eight patches, positive repeats and distinct positive arrival rates")
    if (not burst_sizes or len(set(burst_sizes)) != len(burst_sizes)
            or any(size < 1 or count % size for size in burst_sizes)):
        raise ValueError("Burst sizes must be distinct positive divisors of the patch count")
    cascade, images, indices, expected, receipt = prepare(data, runs, device, count)
    for size in range(1, 9):
        for mode in MODES:
            cascade.serve_batch(images[:size], mode)
    configs = [(mode, cap, wait) for cap, wait in ((1, 0), (8, 8)) for mode in MODES]
    rng = np.random.default_rng(SCHEDULE_SEED)
    streams, all_rows = [], []
    for repeat in range(1, repeats + 1):
        plan = [(rate, burst_size, *entry) for rate in rates for burst_size in burst_sizes for entry in configs]
        for index in rng.permutation(len(plan)):
            rate, burst_size, mode, cap, wait_ms = plan[index]
            offsets = arrival_offsets(count, rate, burst_size)
            wall_start, counter_start = time_ns(), perf_counter_ns()
            rows = play_stream(offsets, cap, wait_ms * 1_000_000,
                               lambda selection: cascade.serve_batch(images[selection], mode))
            counter_elapsed = perf_counter_ns() - counter_start
            wall_elapsed = time_ns() - wall_start
            for row in rows:
                pos = row["position"]
                target, called = expected[mode]
                if (row["prediction"], row["standard_called"]) != (target[pos], called[pos]):
                    raise ValueError(f"Live parity failed for {mode} at held-out patch {indices[pos]} "
                                     f"with cap {cap} and batch size {row['batch_size']}")
                row["dataset_index"] = int(indices[pos])
            key = {"repeat": repeat, "rate": rate, "mode": mode, "batch_cap": cap, "wait_ms": wait_ms,
                   "burst_size": burst_size}
            stream = {**key, **summarize(rows),
                      "wall_minus_counter_ms": (wall_elapsed - counter_elapsed) / 1e6}
            streams.append(stream)
            all_rows.extend({**key, **row} for row in rows)
            print(f"{repeat=} {rate=} {burst_size=} {mode=} cap={cap} p95={stream['p95_ms']:.2f} ms", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    del receipt["warmup_per_mode"]
    receipt.update(rates=rates, repeats=repeats, schedule_seed=SCHEDULE_SEED,
                   burst_sizes=burst_sizes, burst_peak_multiplier=BURST_PEAK_MULTIPLIER,
                   warmup_per_mode="one batch of each size from 1 to 8", streams=streams)
    (output / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--patches", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--rates", type=int, nargs="+", default=[60, 240, 750])
    parser.add_argument("--burst-sizes", type=int, nargs="+", default=[1],
                        help="Requests per cycle (1 is periodic; larger sizes arrive at 4× the mean within a burst).")
    args = parser.parse_args()
    run(args.data, args.runs, args.output, torch.device(args.device), args.patches,
        args.repeats, args.rates, args.burst_sizes)


if __name__ == "__main__":
    main()
