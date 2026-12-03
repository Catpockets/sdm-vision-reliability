"""Audit three full-label CIFAR-100-C families across their five severities."""

import argparse
import csv
import json
from pathlib import Path
from hashlib import file_digest
import pickle

import numpy as np

from audit_cifar_far_ood import ID_SPLITS, METHODS, auc, index_metrics, read_mask
from shift_metrics import fingerprint

N_TEST = 10000
CIFAR_TEST_MD5 = "f0ef6b0ae62326f3e7ffdfab6717acfc"
FAMILIES = ("gaussian_noise", "contrast", "jpeg_compression")
SEVERITIES = (1, 2, 3, 4, 5)


def validate_population(arrays, fine):
    if (not np.array_equal(arrays["dataset_indices"], np.arange(N_TEST))
            or not np.array_equal(arrays["targets"], fine)):
        raise ValueError("Corruption export is not aligned to the official CIFAR-100 test population")


def grouped_risk_counts(confidence, correct):
    order = np.argsort(-confidence, kind="stable")
    scores = confidence[order]
    group_ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    return group_ends + 1, np.cumsum(correct[order])[group_ends]


def grouped_aurc(confidence, correct):
    admitted, right = grouped_risk_counts(confidence, correct)
    risk = 1 - right / admitted
    return float(np.dot(risk, np.diff(np.r_[0, admitted])) / len(confidence))


def audited_policy(arrays, key, labels, recorded):
    confidence, admitted_mask = read_mask(arrays, key, len(labels))
    predictions = arrays[key + "__prediction"]
    classes = int(recorded["classes"])
    if (predictions.shape != labels.shape or not np.issubdtype(predictions.dtype, np.integer)
            or np.any((predictions < 0) | (predictions >= classes))):
        raise ValueError(f"Invalid predictions for {key}")
    correct = predictions == labels
    admitted, correct_admitted = int(admitted_mask.sum()), int((correct & admitted_mask).sum())
    errors = 1 - confidence
    error_auc = auc(errors[~correct], errors[correct]) if 0 < correct.sum() < len(correct) else None
    printed_auc = float(recorded["error_auroc"]) if recorded["error_auroc"] else None
    same_auc = printed_auc is None if error_auc is None else (
        printed_auc is not None and np.isclose(printed_auc, error_auc)
    )
    aurc = grouped_aurc(confidence, correct)
    if (int(recorded["examples"]) != len(labels) or int(recorded["admitted"]) != admitted
            or not np.isclose(float(recorded["full_coverage_accuracy"]), correct.mean())
            or not same_auc
            or not np.isclose(float(recorded["aurc"]), aurc)
            or bool(recorded["accepted_accuracy"]) != bool(admitted)
            or (admitted and not np.isclose(float(recorded["accepted_accuracy"]), correct_admitted / admitted))):
        raise ValueError(f"Metrics disagree with per-image evidence for {key}")
    return {
        "classes": classes, "examples": len(labels), "correct": int(correct.sum()),
        "admitted": admitted, "correct_admitted": correct_admitted,
        "error_auroc": error_auc, "aurc": aurc,
    }


def completed_receipt(folder, backbone, families, severities):
    frozen_path = folder / "frozen_fit.json"
    completed_path = folder / "experiment_metadata.json"
    frozen, completed = (json.loads(path.read_text()) for path in (frozen_path, completed_path))
    id_split = ID_SPLITS[backbone][0]
    if ({**frozen, "status": "complete_benchmark"} != completed or frozen.get("status") != "running"
            or completed["mode"] != "benchmark" or completed["eval_split"] != id_split
            or completed["corruptions"] != list(families) or completed["severities"] != list(severities)
            or completed["corruption_source"]["archive_md5"] != "11f0ed0f1191edbf9fa23466ae6021d3"):
        raise ValueError(f"Unexpected corruption campaign receipt for {backbone}")
    return completed


def audit(folder, backbone, fine, coarse, *, families=FAMILIES, severities=SEVERITIES):
    completed = completed_receipt(folder, backbone, families, severities)
    id_split = ID_SPLITS[backbone][0]
    grid = tuple(f"{name}_s{severity}" for name in families for severity in severities)
    csv_path = folder / "matched_shift_metrics.csv"
    with csv_path.open(newline="") as stream:
        records = index_metrics(list(csv.DictReader(stream)))
    expected_keys = {(condition, *policy) for condition in ("clean", "svhn_ood", *grid)
                     for policy in METHODS[backbone]}
    if records.keys() != expected_keys:
        raise ValueError(f"Incomplete corruption matrix for {backbone}")

    results = []
    verified = {name: fingerprint(folder / name)
                for name in ("frozen_fit.json", "experiment_metadata.json", "matched_shift_metrics.csv")}
    conditions = ("clean", *grid) if backbone == "convnext" else grid
    for condition in conditions:
        path = folder / f"{condition}_outputs.npz"
        with np.load(path, allow_pickle=False) as arrays:
            validate_population(arrays, fine)
            for track, method in sorted(METHODS[backbone]):
                row = records[condition, track, method]
                if row["checkpoint_sha256"] != completed["checkpoint_sha256"] or row["backbone"] != backbone:
                    raise ValueError(f"Checkpoint drift in {backbone}/{condition}")
                labels = coarse if track == "coarse20" else fine
                result = audited_policy(arrays, f"{track}__{method}", labels, row)
                results.append({"condition": condition, "track": track, "method": method, **result})
        verified[path.name] = fingerprint(path)
    return {"backbone": backbone, "checkpoint_sha256": completed["checkpoint_sha256"],
            "id_reference_split": id_split, "corruption_source": completed["corruption_source"],
            "artifacts": verified, "rows": results}


def plot(report, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ("#236577", "#9A4D39")
    models = ("ResNet-18, fine labels", "ConvNeXt, 100 calibration labels/class")
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.5), sharex=True, sharey="row", layout="constrained")
    for column, family in enumerate(FAMILIES):
        for model, track, color in zip(report["results"], ("fine100", "enlarged_100"), colors, strict=True):
            rows = {r["condition"]: r for r in model["rows"]
                    if (r["track"], r["method"]) == (track, "temperature")}
            selected = [rows[f"{family}_s{s}"] for s in SEVERITIES]
            metrics = ([100 * r["correct"] / r["examples"] for r in selected],
                       [100 * r["correct_admitted"] / r["admitted"] if r["admitted"] else np.nan for r in selected])
            for panel, values in zip(axes[:, column], metrics, strict=True):
                panel.plot(SEVERITIES, values, marker="o", ms=4, lw=2, color=color)
        axes[0, column].set_title(("Gaussian noise", "Contrast", "JPEG compression")[column], weight="bold")
        axes[1, column].axhline(95, ls="--", lw=1.2, color="#686E76")
        axes[1, column].set_xticks(SEVERITIES)
        axes[1, column].set_xlabel("Severity")
    axes[0, 0].set_ylabel("Full-coverage accuracy (%)")
    axes[1, 0].set_ylabel("Temperature admitted accuracy (%)")
    for ax in axes.flat:
        ax.set_ylim(0, 103)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E5E9ED")
        ax.set_axisbelow(True)
    handles = [Line2D([0], [0], color=color, lw=2, label=name) for color, name in zip(colors, models, strict=True)]
    handles.append(Line2D([0], [0], color="#686E76", ls="--", label="95% calibration target"))
    fig.legend(handles=handles, ncols=3, loc="outside lower center", frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def official_test_labels(path):
    with path.open("rb") as stream:
        if file_digest(stream, "md5").hexdigest() != CIFAR_TEST_MD5:
            raise ValueError("Expected the test file from the official CIFAR-100 archive")
        stream.seek(0)
        data = pickle.load(stream, encoding="latin1")
    fine, coarse = (np.asarray(data[name]) for name in ("fine_labels", "coarse_labels"))
    if fine.shape != (N_TEST,) or coarse.shape != (N_TEST,):
        raise ValueError("Unexpected official test label population")
    return fine, coarse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resnet", type=Path, required=True)
    parser.add_argument("--convnext", type=Path, required=True)
    parser.add_argument("--cifar-test", type=Path, required=True, help="Official cifar-100-python/test file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    fine, coarse = official_test_labels(args.cifar_test)
    report = {
        "test_file_sha256": fingerprint(args.cifar_test),
        "families": list(FAMILIES), "severities": list(SEVERITIES),
        "results": [audit(folder, backbone, fine, coarse) for backbone, folder in
                    (("resnet18", args.resnet), ("convnext", args.convnext))],
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if args.plot:
        plot(report, args.plot)


if __name__ == "__main__":
    main()
