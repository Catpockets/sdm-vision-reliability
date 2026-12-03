"""Publish the matched reserve sweeps without per-request timing exports."""

import argparse
import json
from pathlib import Path

from collect_cascade_paper_evidence import index_rows, read_receipt

FIELDS = ("rate", "arrival_pattern", "batch_wait_ms", "response_deadline_ms")
POLICIES = {
    "convnext", "convnext_immediate", "resnet", "sdm_cached", "temperature",
    *(f"{method}_budgeted_{reserve}ms" for method in ("sdm_cached", "temperature") for reserve in (10, 30, 50)),
}


def collect(initial, repeat):
    sources = {}
    runs = {
        name: read_receipt(path, name, sources)
        for name, path in (("initial", initial), ("repeat", repeat))
    }
    if len({receipt["requests_sha256"] for receipt in runs.values()}) != 2:
        raise ValueError("Expected two separate live request exports")
    grouped = {}
    for name, receipt in runs.items():
        pooled = index_rows(receipt["pooled"], *FIELDS, "policy")
        frontiers = index_rows(receipt["accuracy_frontiers"], *FIELDS)
        configurations = {(180, pattern, 10, 100) for pattern in ("poisson", "periodic")}
        observations = []
        for key in sorted(configurations):
            rows = {policy: pooled[key + (policy,)] for policy in sorted(POLICIES)}
            baseline = rows["convnext"]
            for row in rows.values():
                if (row["draws"] != 5 or row["requests"] != 480
                        or not 0 <= row["correct_on_time"] <= min(row["correct"], row["on_time"])
                        or not max(row["on_time"], row["correct"], row["fallback_calls"]) <= row["requests"]
                        or row["baseline_on_time"] != baseline["on_time"]
                        or row["on_time"] != row["baseline_on_time"] + row["only_policy_on_time"] - row["only_baseline_on_time"]):
                    raise ValueError(f"Inconsistent response counts in {name}/{key}/{row['policy']}")
            options = [
                {field: row[field] for field in (
                    "policy", "requests", "correct", "correct_on_time", "on_time", "fallback_calls",
                )}
                for row in rows.values()
            ]
            observations.append(dict(zip(FIELDS, key, strict=True)) | {
                "frontier": frontiers[key]["policies"], "policies": options,
            })
        grouped[name] = {
            "report_sha256": receipt["report_sha256"],
            "requests_sha256": receipt["requests_sha256"],
            "conditions": observations,
        }
    return {
        "scope": "Observed response-deadline and accuracy counts from two matched live sweeps on one shared host.",
        "sources": sources,
        "runs": grouped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audits", required=True, nargs=2, type=Path, metavar=("INITIAL", "REPEAT"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = collect(*args.audits)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
