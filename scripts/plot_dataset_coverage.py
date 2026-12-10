"""Plot the clean held-out coverage of the five benchmark datasets."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ASSETS = Path(__file__).resolve().parents[1] / "docs/assets/clean-analysis-2026-10-29"
DATASET_COLORS = {
    "mnist": "#0072B2",
    "kmnist": "#D55E00",
    "fashion_mnist": "#008560",
    "emnist_balanced": "#99558B",
    "cifar100": "#926400",
}


def plot_coverage(budget, output):
    groups = json.loads((ASSETS / "evidence.json").read_text())["groups"]
    datasets = {group["dataset"]: group for group in groups}
    track = {25: "standard_25", 100: "enlarged_100"}[budget]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    fig.subplots_adjust(left=.21, right=.98, bottom=.17, top=.76, wspace=.12)
    fig.suptitle("Test coverage across five datasets", y=.97, fontsize=21, weight="bold")
    fig.text(.5, .865, f"95% calibration target  •  {budget} calibration images per class",
             ha="center", fontsize=12)
    for ax, (method, title) in zip(axes, [("sdm_identity", "Shared SDM"), ("temperature", "Temperature")]):
        for row, (dataset, color) in enumerate(DATASET_COLORS.items()):
            group = datasets[dataset]
            policy, = (p for p in group["policies"] if p["method"] == method and p["track"] == track)
            value = policy["coverage"] * 100
            ax.barh(row, value, height=.49, color=color)
            if value == 0:
                ax.plot(0, row, "o", color=color, markersize=5, clip_on=False)
            ax.text(value + 2, row, f"{value:.2f}".rstrip("0").rstrip(".") + "%",
                    va="center", fontsize=10)
        ax.set(title=title, xlim=(0, 125), xticks=[0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(DATASET_COLORS)), [
        f"{datasets[key]['title']} ({datasets[key]['classes']})" for key in DATASET_COLORS
    ])
    axes[0].invert_yaxis()
    fig.supxlabel("Share of held-out test images admitted", y=.035, fontsize=12)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(25, 100), default=100)
    parser.add_argument("--output", type=Path, default=ASSETS / "dataset-coverage.png")
    args = parser.parse_args()
    plot_coverage(args.budget, args.output)
