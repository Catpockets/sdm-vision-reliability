"""Publish the fixed-mask and live eligible-only scoring measurements."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median

from collect_cascade_paper_evidence import index_rows, read_receipt

POLICIES = ("sdm_cached_budgeted", "sdm_cached_budgeted_skip_expired", "sdm_cached_budgeted_eligible_only")


def matched_timings(path, name, sources, alternatives):
    content = path.read_bytes()
    sources[name] = {"file": path.name, "sha256": sha256(content).hexdigest()}
    records = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(StringIO(content.decode()))]
    indexed = index_rows(records, "draw", "batch_size", "eligible_count", "pair")
    expected = {(draw, 8, count, pair) for draw in range(1, 6) for count in (1, 4, 7) for pair in range(20)}
    keys = ("scored_ns", *alternatives.values())
    if indexed.keys() != expected or any(min(r[key] for key in keys) <= 0 for r in records):
        raise ValueError("Expected positive paired timings for every draw and eligible count")

    data = []
    for count in (1, 4, 7):
        for region in (True, False):
            pairs = [r for r in records if r["eligible_count"] == count and (r["draw"] != 5) == region]
            for method, key in alternatives.items():
                differences = [r["scored_ns"] - r[key] for r in pairs]
                data.append({
                    "eligible_count": count, "batch_size": 8, "region_present": region, "pairs": len(pairs),
                    "method": method, "median_paired_saving_ms": median(differences) / 1e6,
                    "faster_pairs": sum(gap > 0 for gap in differences),
                })
    return data


def collect(args):
    sources = {}
    direct = {
        "arbitrary_mask": matched_timings(args.direct_pairs, "fixed_mask_pairs", sources, {"gather": "shortcut_ns"}),
        "suffix": matched_timings(args.suffix_pairs, "suffix_pairs", sources,
                                  {"gather": "shortcut_ns", "slice": "slice_ns"}),
    }
    live = []
    for name, path in zip(("initial", "repeat", "suffix"), args.runs, strict=True):
        report = read_receipt(path, name, sources)
        rows = index_rows(report["summary"], "rate", "arrival_pattern", "policy", "timeout_ms")
        if (not report["compare_score_eligible"] or not report["compare_skip_expired"]
                or report["response_deadline_ms"] != 100 or report["fallback_reserve_ms"] != 30):
            raise ValueError(f"Unexpected scoring protocol in {name}")
        for pattern in ("poisson", "periodic"):
            policies = []
            methods = POLICIES + (("sdm_cached_budgeted_score_suffix",) if name == "suffix" else ())
            for method in methods:
                row = rows[360, pattern, method, 10]
                if row["requests"] != 480 or row["routing_disagreements"] or row["prediction_disagreements"]:
                    raise ValueError(f"Invalid routing outcomes in {name}/{pattern}/{method}")
                policies.append({
                    "policy": method, **{key: row[key] for key in (
                        "requests", "correct_on_time", "p95_ms", "ineligible_before_scoring",
                    )},
                    "correct": round(row["accuracy"] * row["requests"]),
                    "fallback_calls": round(row["fallback_fraction"] * row["requests"]),
                })
            live.append({"run": name, "arrival_pattern": pattern, "rate": 360, "policies": policies})
    return {"sources": sources, "matched_batch_timings": direct, "live": live}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, type=Path, required=True, metavar=("INITIAL", "REPEAT", "SUFFIX"))
    parser.add_argument("--direct-pairs", type=Path, required=True)
    parser.add_argument("--suffix-pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
