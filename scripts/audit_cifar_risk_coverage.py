"""Publish ConvNeXt risk–coverage and calibration from the verified CIFAR-100-C grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_cifar_corruption_grid import merge_receipts
from audit_cifar_corruption_slices import grouped_risk_counts, official_test_labels
from audit_cifar_far_ood import read_mask
from shift_metrics import fingerprint

PANELS = {"clean": "Clean CIFAR-100", "gaussian_noise_s1": "Gaussian noise · severity 1",
          "gaussian_noise_s3": "Gaussian noise · severity 3", "gaussian_noise_s5": "Gaussian noise · severity 5"}
PLOT_METHODS = {"softmax": ("Raw softmax", "#485471", "--"),
                "temperature": ("Temperature", "#157880", "-"),
                "sdm_identity": ("Identity SDM", "#B74C54", "-")}


def curve_metrics(confidence, correct):
    counts, right = grouped_risk_counts(confidence, correct)
    # Integer counts preserve the exact 95% boundary after score ties enter together.
    eligible = np.flatnonzero(right * 100 >= counts * 95)
    best = int(counts[eligible[-1]]) if len(eligible) else 0
    # Bin zero with the lowest group and put ties at the upper edge of each bin.
    bins = np.searchsorted(np.linspace(0, 1, 16)[1:], confidence, side="left")
    bin_correct = np.bincount(bins, weights=correct, minlength=15)
    bin_confidence = np.bincount(bins, weights=confidence, minlength=15)
    ece = float(np.abs(bin_correct - bin_confidence).sum() / len(correct))
    return {"retrospective_at_95": best, "ece_15": ece}, counts, 1 - right / counts


def report(folders, test_file, expected_grid):
    fine, coarse = official_test_labels(test_file)
    grid = merge_receipts(folders, "convnext", fine, coarse)
    published = json.loads(expected_grid.read_text())
    checksum = fingerprint(test_file)
    if grid != published["results"][0] or checksum != published["test_file_sha256"]:
        raise ValueError("Input exports do not reproduce the published ConvNeXt grid")
    root_by_condition = {"clean": folders[0]}
    for directory, receipt in zip(folders, grid["receipts"], strict=True):
        root_by_condition.update({f"{name}_s{severity}": directory
                                  for name in receipt["families"] for severity in receipt["severities"]})
    rows, curves = [], {panel: {} for panel in PANELS}
    for condition, directory in root_by_condition.items():
        with np.load(directory / f"{condition}_outputs.npz", allow_pickle=False) as arrays:
            for record in (row for row in grid["rows"] if row["condition"] == condition):
                track, method = record["track"], record["method"]
                key = f"{track}__{method}"
                confidence, _ = read_mask(arrays, key, len(fine))
                measurements, counts, risk = curve_metrics(confidence, arrays[key + "__prediction"] == fine)
                rows.append({**record, **measurements})
                if condition in PANELS and track == "enlarged_100":
                    curves[condition][method] = (counts / len(fine), risk)
    rows.sort(key=lambda row: (row["condition"] != "clean", row["condition"], row["track"], row["method"]))
    return {"checkpoint_sha256": grid["checkpoint_sha256"], "test_file_sha256": checksum,
            "verified_grid_sha256": fingerprint(expected_grid), "rows": rows}, curves


def plot(curves, output):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(9.8, 6.5), sharex=True, layout="constrained")
    for ax, (condition, title) in zip(axes.flat, PANELS.items(), strict=True):
        for method, (label, color, style) in PLOT_METHODS.items():
            coverage, risk = curves[condition][method]
            visible = coverage >= .01
            ax.step(100 * coverage[visible], 100 * risk[visible], where="pre",
                    label=label, color=color, linestyle=style, linewidth=1.35)
        ax.axhline(5, label="5% risk", color="#777777", linewidth=1, linestyle=":")
        ax.set(xlim=(0, 100), ylim=(0, None), title=title)
        ax.grid(alpha=.20)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Test coverage (%)")
    figure.supylabel("Error among admitted predictions (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    figure.savefig(output, dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convnext", type=Path, nargs="+", required=True)
    parser.add_argument("--cifar-test", type=Path, required=True)
    parser.add_argument("--verified-grid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    evidence, curves = report(args.convnext, args.cifar_test, args.verified_grid)
    with args.output.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")
    plot(curves, args.plot)


if __name__ == "__main__":
    main()
