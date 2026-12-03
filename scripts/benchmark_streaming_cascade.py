"""Replay open-loop single-image arrivals through one synchronous cascade worker."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns, sleep

import numpy as np
import torch

from audit_queue_deadlines import guarded_policy_label
from benchmark_subset_cascade import (
    ROOT, TRACKS, load_benchmark_inputs, load_draw_sample, prepare_routes, synchronize,
)

BATCHED = ("convnext", "temperature", "sdm_cached")


def next_dispatch(arrivals, cursor, previous_completion, batch_cap, timeout_ns):
    """Start on the oldest request's deadline or when the batch fills, once the worker is free."""
    oldest = arrivals[cursor]
    last = cursor + batch_cap - 1
    deadline = oldest + timeout_ns
    target = min(deadline, arrivals[last]) if last < len(arrivals) else deadline
    return max(previous_completion, target)


def sleep_until(target_ns):
    remaining = target_ns - perf_counter_ns()
    while remaining > 0:
        sleep(remaining / 1e9)
        remaining = target_ns - perf_counter_ns()


def replay_stream(offsets, batch_cap, timeout_ns, infer, clock=perf_counter_ns, wait=sleep_until,
                  *, with_arrivals=False):
    """Use wall-clock inference and an open-loop schedule independent of worker progress."""
    epoch = clock()
    arrivals = offsets + epoch
    cursor = 0
    previous_completion = epoch
    while cursor < len(arrivals):
        target = next_dispatch(arrivals, cursor, previous_completion, batch_cap, timeout_ns)
        wait(target)
        start = clock()
        stop = min(cursor + batch_cap, np.searchsorted(arrivals, start, side="right"))
        selection = slice(cursor, stop)
        predictions, delegated = (infer(selection, arrivals[selection]) if with_arrivals else infer(selection))
        end = clock()
        for index, prediction, fallback in zip(range(cursor, stop), predictions, delegated, strict=True):
            arrival = arrivals[index]
            yield {
                "index": index, "arrival_ns": int(arrival - epoch), "start_ns": start - epoch,
                "done_ns": end - epoch, "batch_size": stop - cursor,
                "busy_ns": max(0, int(previous_completion - arrival)),
                "fill_ns": start - max(int(arrival), previous_completion),
                "prediction": int(prediction), "fallback": int(fallback),
            }
        cursor, previous_completion = stop, end


def arrival_trace(count, rate, seed):
    rng = np.random.default_rng(seed)
    offsets = np.r_[0, np.cumsum(rng.exponential(1e9 / rate, size=count - 1)).astype(np.int64)]
    # Nanosecond rounding must preserve one arrival per timestamp.
    return np.maximum.accumulate(offsets - np.arange(count)) + np.arange(count)


def paired_arrival_traces(count, rate, seed):
    """Compare spacing at the same number of requests and exact trace duration."""
    poisson = arrival_trace(count, rate, seed)
    periodic = np.rint(np.arange(count) * (1e9 / rate)).astype(np.int64)
    scaled = np.rint(poisson * (int(periodic[-1]) / int(poisson[-1]))).astype(np.int64)
    if min(np.diff(scaled).min(), np.diff(periodic).min()) <= 0:
        raise ValueError("The offered rate must leave distinct nanosecond arrival times")
    return {"poisson": scaled, "periodic": periodic}


def remaining_budget(decision_ns, arrivals_ns, deadline_ms, reserve_ms):
    return decision_ns - arrivals_ns <= (deadline_ms - reserve_ms) * 1_000_000


def summarize(rows):
    arrivals = np.array([row["arrival_ns"] for row in rows])
    starts = np.array([row["start_ns"] for row in rows])
    completions = np.array([row["done_ns"] for row in rows])
    latency = (completions - arrivals) / 1e6
    late = np.array([row["index"] >= row["stream_requests"] * .75 for row in rows])
    batch_sizes = [row["batch_size"] for row in rows]
    p50, p95 = np.percentile(latency, [50, 95])
    return {
        "requests": len(rows), "p50_ms": float(p50), "p95_ms": float(p95),
        "p95_queue_ms": float(np.percentile(starts - arrivals, 95) / 1e6),
        "p95_busy_ms": float(np.percentile([row["busy_ns"] for row in rows], 95) / 1e6),
        "p95_fill_ms": float(np.percentile([row["fill_ns"] for row in rows], 95) / 1e6),
        "p95_last_quarter_ms": float(np.percentile(latency[late], 95)),
        "effective_batch_size": float(len(rows) / sum(1 / size for size in batch_sizes)),
        "fraction_in_full_batches": float(np.mean([row["batch_size"] == row["batch_cap"] for row in rows])),
        "fallback_fraction": float(sum(row["fallback"] for row in rows) / len(rows)),
        "accuracy": float(sum(row["correct"] for row in rows) / len(rows)),
        "prediction_disagreements": sum(row["prediction_disagreement"] for row in rows),
        "routing_disagreements": sum(row["routing_disagreement"] for row in rows),
    }


def stream_configs(batch_cap, waits, reserves, resnet, skip_expired=False, eligible_only=False, score_suffix=False):
    configs = [("convnext_immediate", "convnext", 1, 0, None)]
    methods = BATCHED + (("resnet",) if resnet else ())
    configs.extend((method, method, batch_cap, wait, None) for wait in waits for method in methods)
    configs.extend((guarded_policy_label(method, reserve, len(reserves) > 1), method, batch_cap, wait, reserve)
                   for wait in waits for reserve in reserves for method in ("temperature", "sdm_cached"))
    guarded_sdm = [config for config in configs if config[1] == "sdm_cached" and config[4] is not None]
    if skip_expired:
        configs.extend((f"{label}_skip_expired", method, cap, wait, reserve)
                       for label, method, cap, wait, reserve in guarded_sdm)
    if eligible_only:
        configs.extend((f"{label}_eligible_only", method, cap, wait, reserve)
                       for label, method, cap, wait, reserve in guarded_sdm)
    if score_suffix:
        configs.extend((f"{label}_score_suffix", method, cap, wait, reserve)
                       for label, method, cap, wait, reserve in guarded_sdm)
    return configs


@torch.inference_mode()
def benchmark(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    args.compare_sdm_cache = True
    receipt, evidence, fallback, dataset, routing_hash = load_benchmark_inputs(args, device)
    records, streams = [], []
    compare_deadline = args.response_deadline_ms is not None
    reserves = args.fallback_reserve_ms if compare_deadline else []
    multiple_reserves = len(reserves) > 1
    configs = stream_configs(args.batch_cap, args.wait_ms, reserves, args.include_resnet_only,
                             args.compare_skip_expired, args.compare_score_eligible, args.compare_score_suffix)
    track_score_age = args.compare_score_eligible or args.compare_score_suffix
    compare_spacing = args.compare_periodic_arrivals
    patterns = ("poisson", "periodic") if compare_spacing else ("poisson",)
    experiments = [(pattern, *config) for pattern in patterns for config in configs]

    for draw in range(1, 6):
        budget = evidence["calibration_budgets"][str(draw)]
        route = prepare_routes(args.subsets / f"draw-{draw}", draw, budget, args.track, receipt, fallback, device, True)
        pixels, ids, labels, masks, predictions = load_draw_sample(args, dataset, draw)
        if args.include_resnet_only:
            masks["resnet"] = np.zeros(len(ids), dtype=bool)
        # Warm all supported batch sizes and all inference paths.
        for size in range(1, args.batch_cap + 1):
            for method in dict.fromkeys(config[1] for config in configs):
                route(pixels[:size], method)
        synchronize(device)

        for rate in args.rates:
            seed = [args.seed, draw, rate]
            traces = (paired_arrival_traces(len(ids), rate, seed) if compare_spacing
                      else {"poisson": arrival_trace(len(ids), rate, seed)})
            order = np.random.default_rng([args.seed, rate, draw]).permutation(len(experiments))
            for index in order:
                pattern, label, method, cap, wait_ms, reserve = experiments[index]
                offsets = traces[pattern]

                budgeted = reserve is not None
                decision_age = None
                batch_start = 0
                score_skipped = False
                score_age = None

                def infer(selection, arrivals=None):
                    nonlocal batch_start, score_skipped, score_age
                    batch_start = selection.start
                    score_skipped = False
                    score_age = None

                    def allow_fallback():
                        nonlocal decision_age
                        now = perf_counter_ns()
                        decision_age = now - arrivals
                        return remaining_budget(now, arrivals, args.response_deadline_ms, reserve)

                    def skip_before_scoring():
                        nonlocal score_skipped
                        score_skipped = not allow_fallback().any()
                        return score_skipped

                    def eligible_for_scoring():
                        nonlocal score_age
                        eligible = allow_fallback()
                        score_age = decision_age
                        return eligible

                    shortcut = skip_before_scoring if label.endswith("_skip_expired") else None
                    use_slice = label.endswith("_score_suffix")
                    candidates = eligible_for_scoring if use_slice or label.endswith("_eligible_only") else None
                    result = route(pixels[selection], method, allow_fallback if budgeted else None, shortcut,
                                   candidates, use_score_slice=use_slice)
                    synchronize(device)
                    return result

                stream = {"draw": draw, "rate": rate, "policy": label, "timeout_ms": wait_ms}
                if compare_spacing:
                    stream["arrival_pattern"] = pattern
                if multiple_reserves:
                    stream["fallback_reserve_ms"] = reserve or 0
                for row in replay_stream(offsets, cap, wait_ms * 1_000_000, infer, with_arrivals=budgeted):
                    item = row["index"]
                    wanted = masks[method][item]
                    age = int(decision_age[item - batch_start]) if budgeted else -1
                    withheld = budgeted and wanted and not remaining_budget(
                        age, 0, args.response_deadline_ms, reserve
                    )
                    expected_prediction = predictions["resnet" if withheld else method][item]
                    record = stream | row | {
                        "batch_cap": cap, "test_id": int(ids[item]), "stream_requests": len(ids),
                        "correct": int(row["prediction"] == labels[item]),
                        "prediction_disagreement": int(row["prediction"] != expected_prediction),
                        "routing_disagreement": int(row["fallback"] != (wanted and not withheld)),
                    }
                    if compare_deadline:
                        record.update(unguarded_fallback=int(wanted), withheld_fallback=int(withheld),
                                      fallback_decision_age_ns=age)
                    if args.compare_skip_expired:
                        record["routing_score_skipped"] = int(score_skipped)
                    if track_score_age:
                        initial_age = int(score_age[item - batch_start]) if score_age is not None else -1
                        record["score_decision_age_ns"] = initial_age
                        record["ineligible_before_scoring"] = int(initial_age >= 0 and not remaining_budget(
                            initial_age, 0, args.response_deadline_ms, reserve
                        ))
                    records.append(record)
                last = records[-1]
                streams.append(stream | {"drain_ms": (last["done_ns"] - last["arrival_ns"]) / 1e6,
                                         "realized_arrivals_per_second": float((len(ids) - 1) * 1e9 / offsets[-1])})
            print(f"Draw {draw}, {rate} arrivals/s complete", flush=True)

    summary = []
    for rate in args.rates:
        for pattern, label, _, _, wait, reserve in experiments:
            selected = [r for r in records if r["rate"] == rate and r["policy"] == label and r["timeout_ms"] == wait
                        and r.get("arrival_pattern", "poisson") == pattern]
            row = {"rate": rate, "policy": label, "timeout_ms": wait, **summarize(selected)}
            if compare_spacing:
                row["arrival_pattern"] = pattern
            if multiple_reserves:
                row["fallback_reserve_ms"] = reserve or 0
            if compare_deadline:
                on_time = [r for r in selected if r["done_ns"] - r["arrival_ns"] <= args.response_deadline_ms * 1_000_000]
                row.update(on_time=len(on_time), correct_on_time=sum(r["correct"] for r in on_time),
                           withheld_fallback=sum(r["withheld_fallback"] for r in selected))
            if args.compare_skip_expired:
                row["routing_scores_skipped"] = sum(r["routing_score_skipped"] for r in selected)
            if track_score_age:
                row["ineligible_before_scoring"] = sum(r["ineligible_before_scoring"] for r in selected)
            summary.append(row)
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    report = {
        "source_revision": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "device": str(device), "host_cpu": cpu, "platform": platform.platform(), "torch": str(torch.__version__),
        "threads": args.threads, "samples": args.samples, "seed": args.seed, "track": args.track,
        "batch_cap": args.batch_cap, "input_routing_sha256": routing_hash,
        "arrival_model": "Seeded Poisson arrival deadlines with open-loop wall-clock replay.",
        "scope": "One warmed inference worker from scheduled arrival of decoded pixels to CPU prediction.",
        "streams": streams, "summary": summary,
    }
    if compare_spacing:
        report["arrival_model"] = "Seeded Poisson and evenly spaced open-loop arrivals at equal trace duration."
    if compare_deadline:
        report["response_deadline_ms"] = args.response_deadline_ms
        if multiple_reserves:
            report["fallback_reserves_ms"] = reserves
        else:
            report["fallback_reserve_ms"] = reserves[0]
    if args.include_resnet_only:
        report["include_resnet_only"] = True
    if args.compare_skip_expired:
        report["compare_skip_expired"] = True
    if args.compare_score_eligible:
        report["compare_score_eligible"] = True
    if args.compare_score_suffix:
        report["compare_score_suffix"] = True
    return report, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("subsets", "routing", "convnext-checkpoint", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--routing-sha256", required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--track", choices=TRACKS, default="enlarged")
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--batch-cap", type=int, default=8)
    parser.add_argument("--rates", type=int, nargs="+", default=[40, 100, 180])
    parser.add_argument("--wait-ms", type=int, nargs="+", default=[10, 30])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare-periodic-arrivals", action="store_true",
                        help="Interleave Poisson and evenly spaced traces of equal duration")
    parser.add_argument("--response-deadline-ms", type=int,
                        help="Add cascades that skip fallback when less than the reserve remains")
    parser.add_argument("--fallback-reserve-ms", type=int, nargs="+", default=[30])
    parser.add_argument("--include-resnet-only", action="store_true",
                        help="Include ResNet without confidence scoring or fallback")
    parser.add_argument("--compare-skip-expired", action="store_true",
                        help="Compare guarded SDM to skipping SDM scores when no request can use fallback")
    parser.add_argument("--compare-score-eligible", action="store_true",
                        help="Compare guarded SDM to scoring only requests with remaining fallback budget")
    parser.add_argument("--compare-score-suffix", action="store_true",
                        help="Slice contiguous eligible rows before scoring rather than gathering embeddings")
    args = parser.parse_args()
    if (args.compare_skip_expired or args.compare_score_eligible or args.compare_score_suffix) and args.response_deadline_ms is None:
        parser.error("Comparing score shortcuts requires a response deadline")
    reserves = args.fallback_reserve_ms
    if args.response_deadline_ms is not None and (
        not 0 < min(reserves) <= max(reserves) < args.response_deadline_ms or len(set(reserves)) != len(reserves)
    ):
        parser.error("Fallback reserves must be distinct, positive and smaller than the response deadline")
    if (args.samples < max(4, args.batch_cap) or min(args.batch_cap, args.threads, args.seed + 1) < 1
            or any(min(values) < 1 or len(set(values)) != len(values) for values in (args.rates, args.wait_ms))):
        parser.error("Use at least four samples, positive distinct rates and waits, a positive batch cap and a nonnegative seed")
    args.output.mkdir(parents=True, exist_ok=False)
    report, records = benchmark(args)
    (args.output / "streaming.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.output / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records):,} arrivals across {len(report['streams'])} streams.", flush=True)


if __name__ == "__main__":
    main()
