"""Compare realized fallback routing with random allocation and a label-aware ceiling."""

import argparse
import csv
import json
from pathlib import Path

from evaluate_subset_cascade import TRACKS
from cifar100_subsets import atomic_json
from shift_metrics import fingerprint


def budget_bounds(examples, primary_correct, convnext_only_correct, resnet_only_correct, calls):
    """Compute expected random correctness and the best exact-budget assignment."""
    gains = convnext_only_correct
    harms = resnet_only_correct
    if (not 0 <= gains <= examples - primary_correct or not 0 <= harms <= primary_correct
            or not 0 <= primary_correct <= examples or not 0 <= calls <= examples or not examples):
        raise ValueError("Invalid paired outcomes or fallback budget")

    # Select ConvNeXt-only correct cases first, then agreements, then unavoidable harms.
    ceiling = primary_correct + min(gains, calls) - max(0, calls - (examples - harms))
    random_expected = primary_correct + calls * (gains - harms) / examples
    return random_expected, ceiling


def audit_group(key, rows):
    population = {(r["track"], r["method"]): r for r in rows}
    if len(population) != len(rows):
        raise ValueError(f"Duplicate policies in {key}")
    primary = population.pop(("all", "resnet_only"))
    fallback = population.pop(("all", "convnext_only"))
    examples = primary["examples"]
    gains = primary["losses_vs_fallback_only"]
    harms = primary["gains_vs_fallback_only"]
    primary_correct = primary["correct"]
    if (fallback["examples"] != examples or fallback["correct"] != primary_correct + gains - harms
            or primary["fallback_calls"] != 0 or fallback["fallback_calls"] != examples):
        raise ValueError(f"Inconsistent standalone predictions in {key}")

    draw, corruption, severity = key
    identity = {"draw": draw, "corruption": corruption, "severity": severity}
    audited = []
    for (track, method), row in population.items():
        if track not in TRACKS:
            raise ValueError(f"Unknown calibration track in {key}: {track}")
        calls = row["fallback_calls"]
        selected_gains = gains - row["losses_vs_fallback_only"]
        selected_harms = harms - row["gains_vs_fallback_only"]
        random_expected, ceiling = budget_bounds(examples, primary_correct, gains, harms, calls)
        if (row["examples"] != examples or not 0 <= selected_gains <= gains or not 0 <= selected_harms <= harms
                or selected_gains + selected_harms > calls
                or gains - selected_gains + harms - selected_harms > examples - calls
                or row["correct"] != primary_correct + selected_gains - selected_harms
                or row["correct"] > ceiling):
            raise ValueError(f"Inconsistent allocation counts in {key}/{track}/{method}")
        audited.append({
            **identity, "track": track, "method": method, "examples": examples,
            "resnet_correct": primary_correct, "convnext_correct": fallback["correct"],
            "convnext_only_correct": gains, "resnet_only_correct": harms,
            "convnext_rescues_selected": selected_gains, "convnext_regressions_selected": selected_harms,
            "fallback_calls": calls, "observed_correct": row["correct"],
            "random_expected_correct": random_expected, "oracle_correct_at_budget": ceiling,
            "above_random_correct": row["correct"] - random_expected,
            "headroom_correct": ceiling - row["correct"],
        })

    curve = []
    for fraction in range(0, 101, 10):
        calls = round(examples * fraction / 100)
        random_expected, ceiling = budget_bounds(examples, primary_correct, gains, harms, calls)
        curve.append({
            **identity, "budget_percent": fraction, "examples": examples, "fallback_calls": calls,
            "random_expected_correct": random_expected, "oracle_correct_at_budget": ceiling,
        })
    return audited, curve


def audit(receipts):
    groups = {}
    for receipt in receipts:
        for row in receipt["rows"]:
            key = (row["draw"], row["corruption"], row["severity"])
            policies = groups.setdefault(key, {})
            policy = (row["track"], row["method"])
            if policy in policies and policies[policy] != row:
                raise ValueError(f"Conflicting overlapping results in {key}/{policy}")
            policies[policy] = row
    allocation, frontier = [], []
    for key, policies in sorted(groups.items()):
        rows, curve = audit_group(key, list(policies.values()))
        allocation.extend(rows)
        frontier.extend(curve)
    return allocation, frontier


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cascade", type=Path, nargs="+", required=True, help="One or more cascade.json receipts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipts = [json.loads(path.read_text()) for path in args.cascade]
    if len({r["clean_routing_receipt_sha256"] for r in receipts}) != 1:
        raise ValueError("Cascade receipts must use the same routing evidence")
    allocation, frontier = audit(receipts)
    if not allocation:
        raise ValueError("No routed policy results to audit")
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "allocation.csv", allocation)
    write_csv(args.output / "budget-frontier.csv", frontier)
    atomic_json(args.output / "audit.json", {
        "source_sha256": [fingerprint(path) for path in args.cascade],
        "comparison_scope": "Per-draw, per-condition exact call budgets; random expectation and retrospective label-aware ceiling.",
        "allocation": allocation,
        "budget_frontier": frontier,
    })


if __name__ == "__main__":
    main()
