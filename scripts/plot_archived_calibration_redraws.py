"""Plot paired test coverage from the published archived calibration redraws."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"


def coverage_by_draw(result, budgets, seeds):
    coverage = []
    examples = result["test_examples"]
    if examples < 1:
        raise ValueError("Expected a positive official test population")
    for budget in budgets:
        rows = result["draws_by_budget"][str(budget)]
        by_seed = {row["draw_seed"]: row for row in rows}
        if len(by_seed) != len(rows) or set(by_seed) != set(seeds):
            raise ValueError("Each budget must contain the same distinct draw seeds")
        counts = [by_seed[seed]["class_specific_selection"]["test_sdm"]["admitted"] for seed in seeds]
        if any(not 0 <= count <= examples for count in counts):
            raise ValueError("Test admissions fall outside the population")
        coverage.append(np.array(counts) / examples)
    return np.array(coverage)


def plot(evidence, output):
    by_dataset = {row["dataset"]: row for row in evidence["results"]}
    budgets = evidence["draw_budgets"]
    seeds = evidence["draw_seeds"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, layout="constrained")
    panels = (("fashion_mnist", "Fashion-MNIST", "#17677C"),
              ("emnist_balanced", "EMNIST Balanced", "#985125"))
    for axis, (dataset, title, color) in zip(axes, panels, strict=True):
        coverage = coverage_by_draw(by_dataset[dataset], budgets, seeds)
        axis.plot(budgets, coverage, color=color, alpha=.24, linewidth=.75, marker="o", markersize=2.5)
        axis.plot(budgets, np.median(coverage, axis=1), color=color, linewidth=2.6,
                  marker="D", markersize=6, markeredgecolor="white", markeredgewidth=.9)
        axis.set_title(title, loc="left", weight="bold")
        axis.set(xticks=budgets, xlabel="Calibration labels per class", ylim=(-.01, .36))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.set_yticks(np.arange(0, .36, .05))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Official test coverage")
    figure.savefig(output, dpi=190)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ASSETS / "archived-calibration-redraws.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.input.read_text()), args.output)


if __name__ == "__main__":
    main()
