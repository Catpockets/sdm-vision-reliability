"""Reconcile completed CIFAR-100-C receipts into one full 75-slice grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_cifar_corruption_slices import SEVERITIES, audit, official_test_labels
from shift_metrics import fingerprint

FAMILIES = ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
            "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
            "elastic_transform", "pixelate", "jpeg_compression")
GRID = {(family, severity) for family in FAMILIES for severity in SEVERITIES}
FIT_FIELDS = ("alpha", "checkpoint_sha256", "config", "corruption_source", "eval_split",
              "evaluation_driver_sha256", "fit_identity", "metric_definition", "metric_source_sha256",
              "mode", "sdm_variant", "tracks")


def validate_scopes(scopes):
    seen = set()
    for families, severities in scopes:
        scope = {(family, severity) for family in families for severity in severities}
        if len(scope) != len(families) * len(severities) or not scope or scope - GRID:
            raise ValueError("Unsupported or repeated CIFAR-100-C condition in receipt")
        if seen & scope:
            raise ValueError("Duplicate CIFAR-100-C conditions across receipts")
        seen |= scope
    missing = GRID - seen
    if missing:
        raise ValueError(f"Incomplete CIFAR-100-C grid: missing {len(missing)} slices")


def merge_receipts(folders, backbone, fine, coarse):
    receipts = [json.loads((root / "experiment_metadata.json").read_text()) for root in folders]
    scopes = [(r["corruptions"], r["severities"]) for r in receipts]
    validate_scopes(scopes)
    signature = {key: receipts[0][key] for key in FIT_FIELDS}
    if any({key: receipt[key] for key in FIT_FIELDS} != signature for receipt in receipts[1:]):
        raise ValueError(f"Frozen identity differs across {backbone} receipts")

    groups, rows, clean, anchors = [], [], None, None
    for folder, (families, severities) in zip(folders, scopes, strict=True):
        audited = audit(folder, backbone, fine, coarse, families=families, severities=severities)
        current_anchors = {name: fingerprint(folder / name) for name in ("clean_outputs.npz", "svhn_ood_outputs.npz")}
        if anchors is None:
            anchors = current_anchors
        elif anchors != current_anchors:
            raise ValueError(f"Clean or SVHN anchor changes across {backbone} receipts")
        reference = [row for row in audited["rows"] if row["condition"] == "clean"]
        if clean is None:
            clean = reference
        elif reference != clean:
            raise ValueError(f"Clean reference differs across {backbone} receipts")
        rows.extend(row for row in audited["rows"] if row["condition"] != "clean")
        groups.append({"families": families, "severities": severities, "artifacts": audited["artifacts"]})

    condition_order = {f"{family}_s{severity}": index for index, (family, severity) in enumerate(
        (family, severity) for family in FAMILIES for severity in SEVERITIES
    )}
    rows.sort(key=lambda row: (condition_order[row["condition"]], row["track"], row["method"]))
    return {
        "backbone": backbone, "checkpoint_sha256": signature["checkpoint_sha256"],
        "id_reference_split": signature["eval_split"], "metric_definition": signature["metric_definition"],
        "corruption_source": signature["corruption_source"], "anchors": anchors,
        "receipts": groups, "rows": clean + rows,
    }


def plot(report, output):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    resnet, convnext = [
        {(r["condition"], r["track"], r["method"]): r for r in model["rows"]}
        for model in report["results"]
    ]
    conditions = [[f"{family}_s{severity}" for severity in SEVERITIES] for family in FAMILIES]

    def precision(rows, condition, track):
        row = rows[condition, track, "temperature"]
        return 100 * row["correct_admitted"] / row["admitted"] if row["admitted"] else np.nan

    matrices = (
        [[precision(resnet, c, "fine100") for c in group] for group in conditions],
        [[precision(convnext, c, "enlarged_100") for c in group] for group in conditions],
        [[convnext[c, "enlarged_100", "temperature"]["aurc"]
          - convnext[c, "enlarged_100", "sdm_identity"]["aurc"] for c in group] for group in conditions],
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 7), sharey=True, layout="constrained")
    titles = ("ResNet temperature\nAdmitted accuracy (%)", "ConvNeXt temperature\nAdmitted accuracy (%)",
              "ConvNeXt SDM ranking\nTemperature AURC minus SDM AURC")
    width = max(abs(value) for row in matrices[2] for value in row)
    for index, (ax, title, values) in enumerate(zip(axes, titles, matrices, strict=True)):
        if index < 2:
            image = ax.imshow(values, vmin=0, vmax=100, cmap="viridis", aspect="auto")
        else:
            image = ax.imshow(values, norm=TwoSlopeNorm(0, -width, width), cmap="BrBG", aspect="auto")
        ax.set_title(title, weight="bold")
        ax.set_xticks(range(5), SEVERITIES)
        ax.set_xlabel("Severity")
        fig.colorbar(image, ax=ax, fraction=.05, pad=.04)
    axes[0].set_yticks(range(len(FAMILIES)), [label.replace("_", " ").replace("jpeg", "JPEG") for label in FAMILIES])
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resnet", type=Path, nargs="+")
    parser.add_argument("--convnext", type=Path, nargs="+")
    parser.add_argument("--cifar-test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if not (args.resnet or args.convnext):
        parser.error("Provide completed receipts for at least one backbone")
    if args.plot and not (args.resnet and args.convnext):
        parser.error("The comparison figure requires receipts from both backbones")
    fine, coarse = official_test_labels(args.cifar_test)
    report = {
        "test_file_sha256": fingerprint(args.cifar_test),
        "families": list(FAMILIES), "severities": list(SEVERITIES),
        "results": [merge_receipts(paths, backbone, fine, coarse)
                    for backbone, paths in (("resnet18", args.resnet), ("convnext", args.convnext)) if paths],
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if args.plot:
        plot(report, args.plot)


if __name__ == "__main__":
    main()
