"""Compare paired live request outcomes at end-to-end response deadlines."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

BASELINE = "convnext"
POLICIES = ("convnext_immediate", BASELINE, "temperature", "sdm_cached")
GUARDED_POLICIES = ("temperature_budgeted", "sdm_cached_budgeted")
CONFIG = ("rate", "arrival_pattern", "batch_wait_ms", "policy", "response_deadline_ms")
COUNTS = ("requests", "on_time", "baseline_on_time", "only_policy_on_time",
          "only_baseline_on_time", "correct_on_time", "correct", "fallback_calls")


def guarded_policy_label(method, reserve, multiple):
    return f"{method}_budgeted_{reserve}ms" if multiple else f"{method}_budgeted"


def compare(requests, baseline, deadline_ms):
    """Count on-time outcomes for a fixed deadline relative to equally batched ConvNeXt."""
    deadline_ns = deadline_ms * 1_000_000
    on_time = baseline_on_time = gained = lost = correct_on_time = 0
    correct = calls = 0
    for request, reference in zip(requests, baseline, strict=True):
        met = request["latency_ns"] <= deadline_ns
        baseline_met = reference["latency_ns"] <= deadline_ns
        on_time += met
        baseline_on_time += baseline_met
        gained += met and not baseline_met
        lost += baseline_met and not met
        correct_on_time += met and request["correct"]
        correct += request["correct"]
        calls += request["fallback"]
    return {
        "requests": len(requests), "on_time": on_time, "baseline_on_time": baseline_on_time,
        "only_policy_on_time": gained, "only_baseline_on_time": lost,
        "correct_on_time": correct_on_time, "correct": correct, "fallback_calls": calls,
    }


def load_groups(content, samples):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in csv.DictReader(StringIO(content.decode())):
        arrival, start, done, fill, busy = (
            int(row[k]) for k in ("arrival_ns", "start_ns", "done_ns", "fill_ns", "busy_ns")
        )
        correct, fallback = int(row["correct"]), int(row["fallback"])
        if (min(arrival, fill, busy) < 0 or start >= done or start - arrival != fill + busy
                or correct not in (0, 1) or fallback not in (0, 1)
                or any(int(row[k]) for k in ("prediction_disagreement", "routing_disagreement"))):
            raise ValueError("Invalid request timings or routing decisions")
        key = (int(row["draw"]), int(row["rate"]), row.get("arrival_pattern", "poisson"))
        policy, wait = row["policy"], int(row["timeout_ms"])
        index = int(row["index"])
        stream = groups[key][policy, wait]
        if index in stream or int(row["stream_requests"]) != samples:
            raise ValueError(f"Invalid request index in {key}/{policy}/{wait}")
        stream[index] = {
            "test_id": int(row["test_id"]), "arrival_ns": arrival, "latency_ns": done - arrival,
            "correct": correct, "fallback": fallback,
        }
    return groups


def summarize(groups, samples, deadlines, *, budgeted=False, reserves=(), resnet=False, skip_expired=False, eligible_only=False, score_suffix=False):
    policies = POLICIES + (("resnet",) if resnet else ())
    if budgeted:
        policies += GUARDED_POLICIES
    if reserves:
        policies += tuple(guarded_policy_label(method, reserve, True)
                          for reserve in reserves for method in ("temperature", "sdm_cached"))
    guarded_sdm = tuple(policy for policy in policies if policy.startswith("sdm_cached_budgeted"))
    if skip_expired:
        policies += tuple(f"{policy}_skip_expired" for policy in guarded_sdm)
    if eligible_only:
        policies += tuple(f"{policy}_eligible_only" for policy in guarded_sdm)
    if score_suffix:
        policies += tuple(f"{policy}_score_suffix" for policy in guarded_sdm)
    rows = []
    for (draw, rate, pattern), streams in sorted(groups.items()):
        reference_trace = None
        ordered = {}
        for (policy, wait), stream in streams.items():
            if sorted(stream) != list(range(samples)):
                raise ValueError(f"Incomplete stream in draw {draw}/{rate}/{pattern}/{policy}/{wait}")
            requests = [stream[i] for i in range(samples)]
            trace = [(r["test_id"], r["arrival_ns"]) for r in requests]
            if reference_trace is not None and trace != reference_trace:
                raise ValueError(f"Request alignment mismatch in draw {draw}/{rate}/{pattern}")
            reference_trace = trace
            ordered[policy, wait] = requests

        waits = sorted(wait for policy, wait in ordered if policy == BASELINE)
        expected = {("convnext_immediate", 0)} | {(policy, wait) for policy in policies[1:] for wait in waits}
        if not waits or expected != ordered.keys():
            raise ValueError(f"Missing comparable policies in draw {draw}/{rate}/{pattern}")
        for wait in waits:
            baseline = ordered[BASELINE, wait]
            for policy in policies:
                requests = ordered[policy, 0 if policy == "convnext_immediate" else wait]
                for deadline in deadlines:
                    rows.append({
                        "draw": draw, "rate": rate, "arrival_pattern": pattern, "batch_wait_ms": wait,
                        "policy": policy, "response_deadline_ms": deadline,
                        **compare(requests, baseline, deadline),
                    })
    return rows


def pool(rows):
    tables = defaultdict(list)
    for row in rows:
        tables[tuple(row[field] for field in CONFIG)].append(row)
    return [
        dict(zip(CONFIG, config, strict=True))
        | {"draws": len(values)}
        | {field: sum(row[field] for row in values) for field in COUNTS}
        for config, values in tables.items()
    ]


def accuracy_frontiers(pooled):
    """Find the observed tradeoff between total and on-time correct predictions."""
    dimensions = ("rate", "arrival_pattern", "batch_wait_ms", "response_deadline_ms")
    by_configuration = defaultdict(list)
    for row in pooled:
        by_configuration[tuple(row[field] for field in dimensions)].append(row)

    frontiers = []
    for configuration, rows in by_configuration.items():
        if len({row["requests"] for row in rows}) != 1:
            raise ValueError("Accuracy frontiers require identical request counts")
        frontier = [
            row["policy"] for row in rows
            if not any(other["correct"] >= row["correct"]
                       and other["correct_on_time"] >= row["correct_on_time"]
                       and (other["correct"], other["correct_on_time"]) != (row["correct"], row["correct_on_time"])
                       for other in rows)
        ]
        frontiers.append(dict(zip(dimensions, configuration, strict=True)) | {"policies": frontier})
    return frontiers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadlines-ms", nargs="+", type=int, default=[50, 100])
    args = parser.parse_args()
    if min(args.deadlines_ms) < 1 or len(set(args.deadlines_ms)) != len(args.deadlines_ms):
        parser.error("Response deadlines must be positive and distinct")
    report_content = (args.run / "streaming.json").read_bytes()
    report = json.loads(report_content)
    content = (args.run / "requests.csv").read_bytes()
    groups = load_groups(content, report["samples"])
    actual_streams = {(*group, *stream) for group, streams in groups.items() for stream in streams}
    reported_streams = {
        (row["draw"], row["rate"], row.get("arrival_pattern", "poisson"), row["policy"], row["timeout_ms"])
        for row in report["streams"]
    }
    if (not actual_streams or actual_streams != reported_streams
            or len(reported_streams) != len(report["streams"])):
        raise ValueError("Request exports do not match the reported stream count")
    rows = summarize(groups, report["samples"], args.deadlines_ms,
                     budgeted="fallback_reserve_ms" in report,
                     reserves=report.get("fallback_reserves_ms", ()),
                     resnet=report.get("include_resnet_only", False),
                     skip_expired=report.get("compare_skip_expired", False),
                     eligible_only=report.get("compare_score_eligible", False),
                     score_suffix=report.get("compare_score_suffix", False))
    pooled = pool(rows)
    result = {
        "report_sha256": sha256(report_content).hexdigest(),
        "requests_sha256": sha256(content).hexdigest(),
        "scope": "Paired observational replay. Response deadlines include queueing and inference.",
        "pooled": pooled,
        "by_draw": rows,
    }
    if "fallback_reserves_ms" in report:
        result["accuracy_frontiers"] = accuracy_frontiers(pooled)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
