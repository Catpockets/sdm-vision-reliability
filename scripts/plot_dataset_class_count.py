"""Render the five-dataset sweep from held-out counts, including zero admissions."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

ASSETS = Path(__file__).resolve().parents[1] / "docs/assets/dataset-class-count"
STYLES = {
    "mnist": ("MNIST", "#0072B2", "o"),
    "kmnist": ("KMNIST", "#D55E00", "s"),
    "fashion_mnist": ("Fashion-MNIST", "#008560", "^"),
    "emnist_balanced": ("EMNIST Balanced", "#99558B", "D"),
    "cifar100": ("CIFAR-100", "#926400", "X"),
}
COUNTS = [2, 3, 4, 5, 10, 25]


def summarize(rows):
    draws = pd.DataFrame(rows)
    draws["classes"] = draws.classes.map(len)
    draws["coverage"] = draws.admitted / draws.tested
    draws["accuracy"] = draws.correct / draws.tested
    pairs = ["dataset", "budget", "seed"]
    baseline = draws.loc[draws.classes == 2, pairs + ["coverage", "accuracy"]]
    draws = draws.merge(baseline, on=pairs, suffixes=("", "_two"), validate="many_to_one")
    draws["coverage_change_pp"] = 100 * (draws.coverage - draws.coverage_two)
    draws["accuracy_change_pp"] = 100 * (draws.accuracy - draws.accuracy_two)
    return draws.groupby(["dataset", "budget", "classes"], as_index=False).agg(
        draws=("seed", "size"), coverage=("coverage", "mean"), accuracy=("accuracy", "mean"),
        coverage_sd=("coverage", "std"), accuracy_sd=("accuracy", "std"),
        coverage_change_pp=("coverage_change_pp", "mean"), accuracy_change_pp=("accuracy_change_pp", "mean"),
    )


def render(summary, budget):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), sharey=True)
    fig.subplots_adjust(left=.08, right=.97, top=.74, bottom=.24, wspace=.12)
    fig.suptitle("How does adding classes affect performance?", y=.97, fontsize=21, weight="bold")
    fig.text(.5, .865, f"Frozen ConvNeXt with a fresh classifier per subset  •  {budget} calibration images/class",
             ha="center", fontsize=12)
    for ax, metric, title in zip(axes, ["coverage", "accuracy"], ["Shared SDM test coverage", "Classifier top-1 test accuracy"]):
        for key, (name, color, marker) in STYLES.items():
            points = summary.loc[(summary.dataset == key) & (summary.budget == budget)]
            ax.plot([COUNTS.index(k) for k in points.classes], points[metric],
                    marker=marker, color=color, linewidth=2, markersize=6, label=name)
        ax.set(title=title, xlabel="Number of classes", xticks=range(len(COUNTS)), xticklabels=COUNTS,
               xlim=(-.15, 5.15), ylim=(-.03, 1.04), yticks=np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5,
               frameon=False, bbox_to_anchor=(.5, .095))
    fig.text(.5, .05, "Means over five nested class draws. The three 10-class datasets end at 10. SDM calibration target: 95%.",
             ha="center", fontsize=10)
    fig.savefig(ASSETS / f"class-count-cal{budget}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    summary = summarize(json.loads((ASSETS / "draws.json").read_text()))
    summary.to_csv(ASSETS / "summary.csv", index=False, float_format="%.6f")
    for budget in (25, 100):
        render(summary, budget)
