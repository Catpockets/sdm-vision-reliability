"""Publish verified corruption results and fallback budgets for the manuscript."""

import argparse
import json
from pathlib import Path

from collect_cascade_paper_evidence import index_rows, read_receipt

METHODS = ("sdm_local_min1", "temperature_matched_min1")
LABELS = ("Class-specific SDM", "Matched temperature")
EXAMPLES = (
    ("clean", 0, "Clean"),
    ("gaussian_noise", 5, "Gaussian noise 5"),
    ("shot_noise", 5, "Shot noise 5"),
    ("impulse_noise", 5, "Impulse noise 5"),
    ("jpeg_compression", 5, "JPEG compression 5"),
    ("motion_blur", 5, "Motion blur 5"),
)


def load_unique_conditions(receipts):
    unique = {}
    for receipt in receipts:
        rows = index_rows(receipt["rows"], "corruption", "severity", "draw", "track", "base_method")
        for key, row in rows.items():
            if key in unique and unique[key] != row:
                raise ValueError(f"Conflicting guard rows at {key}")
            unique[key] = row
    return unique


def collect(args):
    sources = {}
    allocation = read_receipt(args.allocation, "allocation", sources)
    frozen = read_receipt(args.frozen_guard, "frozen_guard", sources)
    guards = [read_receipt(path, name, sources) for path, name in zip(args.guards, ("original", "transfer"), strict=True)]
    if [r["cascade_receipt_sha256"] for r in guards] != allocation["source_sha256"]:
        raise ValueError("Allocation and guard reports use different cascade receipts")
    if any(r["frozen_guard_sha256"] != sources["frozen_guard"]["sha256"] for r in guards):
        raise ValueError("Guard reports use different validation thresholds")

    audited = index_rows(allocation["allocation"], "corruption", "severity", "draw", "track", "method")
    guarded = load_unique_conditions(guards)
    conditions = sorted({key[:2] for key in audited})
    results = []
    for corruption, severity in conditions:
        for method in METHODS:
            draws = []
            for draw in range(1, 6):
                key = corruption, severity, draw, "enlarged", method
                baseline, guard = audited[key], guarded[key]
                counts = {
                    "examples": baseline["examples"],
                    "resnet_correct": baseline["resnet_correct"],
                    "convnext_correct": baseline["convnext_correct"],
                    "correct": baseline["observed_correct"],
                    "fallback_calls": baseline["fallback_calls"],
                    "expected_random_correct": baseline["random_expected_correct"],
                    "label_aware_ceiling_correct": baseline["oracle_correct_at_budget"],
                    "guard_correct": guard["correct"],
                    "guard_fallback_calls": guard["fallback_calls"],
                    "guard_flagged": guard["flagged"],
                }
                if (guard["examples"], guard["base_correct"], guard["base_fallback_calls"]) != (
                    counts["examples"], counts["correct"], counts["fallback_calls"]
                ):
                    raise ValueError(f"Guard baseline does not reconcile for {key}")
                if (counts["guard_correct"] - counts["correct"] != guard["gains_vs_base"] - guard["losses_vs_base"]
                        or counts["fallback_calls"] - counts["guard_fallback_calls"] != guard["overrides"]):
                    raise ValueError(f"Guard override counts do not reconcile for {key}")
                draws.append({"draw": draw, **counts})
            pooled = {key: sum(row[key] for row in draws) for key in counts}
            results.append({"corruption": corruption, "severity": severity, "method": method,
                            "pooled": pooled, "draws": draws})
    if len(results) != 26:
        raise ValueError("Expected 13 conditions for both policies")
    return {"sources": sources, "frozen_guard": frozen, "calibration_images_per_class": 100, "results": results}


def plot(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = index_rows(data["results"], "corruption", "severity", "method")

    def rate(corruption, severity, method, outcome):
        pool = rows[corruption, severity, method]["pooled"]
        return 100 * pool[outcome] / pool["examples"]

    fig, (allocation, override) = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    positions = range(len(EXAMPLES))
    for key, label, marker, color in (
        ("expected_random_correct", "Random assignment", "o", "#767676"),
        ("correct", "Class-specific SDM", "s", "#2166ac"),
        ("label_aware_ceiling_correct", "Label-aware ceiling", "^", "#16704a"),
    ):
        values = [rate(corruption, severity, METHODS[0], key) for corruption, severity, _ in EXAMPLES]
        allocation.scatter(values, positions, marker=marker, color=color, s=25, label=label)
    allocation.set(yticks=list(positions), yticklabels=[label for _, _, label in EXAMPLES],
                   xlabel="Accuracy at SDM's ConvNeXt call count (%)")
    allocation.set_xlim(42, 101)
    allocation.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=8, ncols=2)

    for method, label, marker, color in zip(METHODS, LABELS, ("s", "D"), ("#2166ac", "#b24a27"), strict=True):
        change = [rate(corruption, severity, method, "guard_correct") - rate(corruption, severity, method, "correct")
                  for corruption, severity, _ in EXAMPLES]
        offset = -0.11 if method == METHODS[0] else 0.11
        override.scatter(change, [i + offset for i in positions], marker=marker, color=color, s=25, label=label)
    override.axvline(0, color="#999999", linewidth=.8)
    override.set(yticks=list(positions), yticklabels=[], xlabel="Accuracy change with noise override (pp)")
    override.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=8, ncols=2)
    for axis in (allocation, override):
        axis.set_ylim(len(EXAMPLES) - 0.75, -0.25)
        axis.grid(axis="x", alpha=.22)
        axis.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("allocation", "frozen-guard", "output", "figure"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--guards", required=True, nargs=2, type=Path, metavar=("ORIGINAL", "TRANSFER"))
    args = parser.parse_args()
    data = collect(args)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    plot(data, args.figure)


if __name__ == "__main__":
    main()
