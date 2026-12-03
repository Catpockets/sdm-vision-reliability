"""Measure cached SDM score cost on matched expired or partially eligible batches."""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from benchmark_subset_cascade import TRACKS, load_benchmark_inputs, load_draw_sample, prepare_routes, synchronize


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    args.compare_sdm_cache = True
    receipt, evidence, fallback, dataset, _ = load_benchmark_inputs(args, device)
    for draw in range(1, 6):
        route = prepare_routes(args.subsets / f"draw-{draw}", draw, evidence["calibration_budgets"][str(draw)],
                               args.track, receipt, fallback, device, compare_cache=True)
        pixels, ids, _, masks, expected = load_draw_sample(args, dataset, draw)
        rng = np.random.default_rng([args.seed, draw])
        for size in args.sizes:
            for count in args.eligible_counts or [0]:
                yield from measure_pairs(route, pixels, ids, masks, expected, draw, size, count, args, rng, device)


def measure_pairs(route, pixels, ids, masks, expected, draw, size, count, args, rng, device):
    expired = np.zeros(size, dtype=bool)
    eligible = expired.copy()
    modes = {"scored_ns": (None, None), "shortcut_ns": (None, lambda: eligible) if count else (lambda: True, None)}
    if args.compare_suffix:
        modes["slice_ns"] = (None, lambda: eligible)

    def exclude_fallback():
        return expired

    for _ in range(3):
        eligible[:count] = True
        for name, options in modes.items():
            route(pixels[:size], "sdm_cached", exclude_fallback, *options, use_score_slice=name == "slice_ns")
    synchronize(device)
    for pair in range(args.pairs_per_size):
        first = int(rng.integers(len(ids) - size + 1))
        members = slice(first, first + size)
        eligible.fill(False)
        if args.compare_suffix:
            eligible[-count:] = True
        elif count:
            eligible[rng.permutation(size)[:count]] = True
        elapsed = {}
        for name in rng.permutation(tuple(modes)):
            start = perf_counter_ns()
            predictions, delegated = route(pixels[members], "sdm_cached", exclude_fallback, *modes[name],
                                           use_score_slice=name == "slice_ns")
            synchronize(device)
            elapsed[name] = perf_counter_ns() - start
            if delegated.any() or not np.array_equal(predictions, expected["resnet"][members]):
                raise ValueError(f"Expired scoring pass failed saved ResNet replay in draw {draw}")
        if count:
            targets = np.where(eligible, expected["sdm_cached"][members], expected["resnet"][members])
            for use_slice in (False, True) if args.compare_suffix else (False,):
                predictions, delegated = route(pixels[members], "sdm_cached", lambda: eligible, None, lambda: eligible,
                                               use_score_slice=use_slice)
                if not np.array_equal(predictions, targets) or not np.array_equal(delegated, eligible & masks["sdm_cached"][members]):
                    raise ValueError(f"Eligible-only pass failed saved route replay in draw {draw}")
        row = {
            "draw": draw, "batch_size": size, "pair": pair,
            **{name: elapsed[name] for name in modes},
        }
        if args.eligible_counts:
            row["eligible_count"] = count
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("subsets", "routing", "convnext-checkpoint", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--routing-sha256", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--pairs-per-size", type=int, default=20)
    parser.add_argument("--eligible-counts", type=int, nargs="+",
                        help="Benchmark selected rows in each batch size and verify the masked fallback predictions")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--track", choices=TRACKS, default="enlarged")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--compare-suffix", action="store_true",
                        help="Compare full, gathered and sliced scoring on the same eligible suffix")
    args = parser.parse_args()
    if args.compare_suffix and not args.eligible_counts:
        parser.error("Comparing a contiguous suffix requires eligible counts")
    if (not 1 <= min(args.sizes) <= max(args.sizes) <= args.samples or len(set(args.sizes)) != len(args.sizes)
            or min(args.threads, args.pairs_per_size, args.seed + 1) < 1):
        parser.error("Use distinct positive sizes within the cohort, positive pairs and threads, and a nonnegative seed")
    if args.eligible_counts and (
        not 0 < min(args.eligible_counts) <= max(args.eligible_counts) < min(args.sizes)
        or len(set(args.eligible_counts)) != len(args.eligible_counts)
    ):
        parser.error("Eligible counts must be distinct and strictly between zero and every batch size")
    rows = list(run(args))
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
