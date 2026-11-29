"""Publish live and matched-batch evidence for the expired SDM score shortcut."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median

from collect_cascade_paper_evidence import index_rows, read_receipt

POLICIES = ("sdm_cached_budgeted", "sdm_cached_budgeted_skip_expired")
RUNS = (("initial", 180), ("repeat", 180), ("stress", 360))


def paired_cost(path, sources):
    content = path.read_bytes()
    sources["direct_pairs"] = {"file": path.name, "sha256": sha256(content).hexdigest()}
    rows = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(StringIO(content.decode()))]
    pairs = index_rows(rows, "draw", "batch_size", "pair")
    expected = {(draw, size, pair) for draw in range(1, 6) for size in (1, 4, 8) for pair in range(20)}
    if pairs.keys() != expected or any(min(row["scored_ns"], row["shortcut_ns"]) <= 0 for row in rows):
        raise ValueError("Expected the full set of positive matched-batch timings")
    summaries = []
    for size in (1, 4, 8):
        for region_present in (True, False):
            matched = [r for r in rows if r["batch_size"] == size and (r["draw"] != 5) == region_present]
            difference = [r["scored_ns"] - r["shortcut_ns"] for r in matched]
            summaries.append({
                "batch_size": size, "region_present": region_present, "pairs": len(matched),
                "median_paired_saving_ms": median(difference) / 1e6,
                "faster_pairs": sum(gap > 0 for gap in difference),
            })
    return summaries


def collect(args):
    sources, live = {}, []
    for (name, rate), path in zip(RUNS, args.runs, strict=True):
        report = read_receipt(path, name, sources)
        if (not report["compare_skip_expired"] or report["response_deadline_ms"] != 100
                or report["fallback_reserve_ms"] != 30 or report["samples"] != 96):
            raise ValueError(f"Unexpected benchmark settings for {name}")
        rows = index_rows(report["summary"], "rate", "arrival_pattern", "policy", "timeout_ms")
        for pattern in ("poisson", "periodic"):
            compared = []
            for policy in POLICIES:
                row = rows[rate, pattern, policy, 10]
                if (row["requests"] != 480 or row["routing_disagreements"] or row["prediction_disagreements"]
                        or not 0 <= row["routing_scores_skipped"] <= row["requests"]):
                    raise ValueError(f"Invalid result for {name}/{pattern}/{policy}")
                compared.append({
                    "policy": policy, "requests": row["requests"],
                    "correct": round(row["accuracy"] * row["requests"]),
                    "correct_on_time": row["correct_on_time"], "p95_ms": row["p95_ms"],
                    "fallback_calls": round(row["fallback_fraction"] * row["requests"]),
                    "requests_skipping_scores": row["routing_scores_skipped"],
                })
            live.append({"run": name, "rate": rate, "arrival_pattern": pattern, "policies": compared})
    return {
        "scope": "Live serving observations and paired all-expired batch timings on one shared host.",
        "sources": sources, "live": live, "paired_score_cost": paired_cost(args.direct_pairs, sources),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, type=Path, required=True, metavar=("INITIAL", "REPEAT", "STRESS"))
    parser.add_argument("--direct-pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
