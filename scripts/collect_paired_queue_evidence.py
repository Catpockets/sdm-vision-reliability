"""Publish latency evidence from two live replays of the same arrival trace."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np

from collect_cascade_paper_evidence import index_rows, read_receipt

NAMES = ("original", "lower_load")
STREAM = ("draw", "rate", "policy", "timeout_ms")
CONFIG = STREAM[1:]
TRACE = ("test_id", "arrival_ns", "prediction", "fallback", "correct")
TIMES = ("latency", "queue", "busy", "fill", "service")


def read_requests(path, samples):
    content = path.read_bytes()
    streams = defaultdict(dict)
    for row in csv.DictReader(content.decode().splitlines()):
        timestamp = {key: int(row[key]) for key in ("arrival_ns", "start_ns", "done_ns", "busy_ns", "fill_ns")}
        wait = timestamp["start_ns"] - timestamp["arrival_ns"]
        service = timestamp["done_ns"] - timestamp["start_ns"]
        if (min(wait, service, timestamp["busy_ns"], timestamp["fill_ns"]) < 0
                or wait != timestamp["busy_ns"] + timestamp["fill_ns"]
                or int(row["prediction_disagreement"]) or int(row["routing_disagreement"])):
            raise ValueError("Invalid latency decomposition or model disagreement")
        key = (int(row["draw"]), int(row["rate"]), row["policy"], int(row["timeout_ms"]))
        index = int(row["index"])
        if index in streams[key] or int(row["stream_requests"]) != samples:
            raise ValueError(f"Invalid request sequence in stream {key}")
        streams[key][index] = (
            tuple(int(row[field]) for field in TRACE),
            (wait + service, wait, timestamp["busy_ns"], timestamp["fill_ns"], service),
        )
    for key, requests in streams.items():
        if sorted(requests) != list(range(samples)):
            raise ValueError(f"Missing requests in stream {key}")
    return streams, {"file": path.name, "sha256": sha256(content).hexdigest()}


def stats(requests):
    timing = np.asarray([values for _, values in requests], dtype=np.float64) / 1e6
    traces = [trace for trace, _ in requests]
    p50, p95 = np.percentile(timing, (50, 95), axis=0)
    return {
        "requests": len(requests),
        "fallback_calls": sum(trace[3] for trace in traces),
        "correct": sum(trace[4] for trace in traces),
        **{f"p50_{key}_ms": float(value) for key, value in zip(TIMES, p50, strict=True)},
        **{f"p95_{key}_ms": float(value) for key, value in zip(TIMES, p95, strict=True)},
    }


def collect(roots):
    sources, metadata, observed, traces = {}, {}, {}, {}
    for name, root in zip(NAMES, roots, strict=True):
        report = read_receipt(root / "streaming.json", f"{name}_report", sources)
        metadata[name] = {key: value for key, value in report.items() if key not in ("streams", "summary")}
        streams, sources[f"{name}_requests"] = read_requests(root / "requests.csv", report["samples"])
        expected_streams = index_rows(report["streams"], *STREAM)
        expected_summary = index_rows(report["summary"], *CONFIG)
        if streams.keys() != expected_streams.keys():
            raise ValueError("Request streams do not match the report")
        traces[name] = {}
        run_draws, groups, schedules = [], defaultdict(list), {}
        for key, stream in sorted(streams.items()):
            ordered = [stream[index] for index in range(report["samples"])]
            traces[name][key] = [trace for trace, _ in ordered]
            arrival_schedule = [trace[:2] for trace in traces[name][key]]
            if schedules.setdefault(key[:2], arrival_schedule) != arrival_schedule:
                raise ValueError(f"Policies use different arrival schedules in {name}/{key[:2]}")
            groups[key[1:]].extend(ordered)
            run_draws.append(dict(zip(STREAM, key, strict=True)) | stats(ordered))
        if groups.keys() != expected_summary.keys():
            raise ValueError("Request configurations do not match the report")
        pooled = []
        for key, requests in sorted(groups.items()):
            row, expected = stats(requests), expected_summary[key]
            if (row["requests"] != expected["requests"]
                    or not isclose(row["p95_latency_ms"], expected["p95_ms"], rel_tol=1e-12)
                    or not isclose(row["p50_latency_ms"], expected["p50_ms"], rel_tol=1e-12)
                    or not isclose(row["p95_queue_ms"], expected["p95_queue_ms"], rel_tol=1e-12)
                    or row["fallback_calls"] / row["requests"] != expected["fallback_fraction"]
                    or row["correct"] / row["requests"] != expected["accuracy"]):
                raise ValueError(f"Requests do not reconcile with {name}/{key}")
            pooled.append(dict(zip(CONFIG, key, strict=True)) | row)
        observed[name] = {"pooled": pooled, "draws": run_draws}

    if metadata["original"] != metadata["lower_load"] or traces["original"] != traces["lower_load"]:
        raise ValueError("The two runs must use identical images, arrivals, policies and model decisions")
    return {
        "scope": "Two observational runs on one host under different background load and power conditions.",
        "matching": "The run metadata, test IDs, arrivals, predictions and fallback decisions match exactly.",
        "sources": sources,
        "run_protocol": metadata["original"],
        "matched_streams": len(traces["original"]),
        "matched_requests_per_run": sum(len(trace) for trace in traces["original"].values()),
        "runs": observed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=2, type=Path, required=True, metavar=("ORIGINAL", "LOWER_LOAD"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.runs), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
