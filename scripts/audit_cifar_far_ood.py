"""Reconcile full SVHN evaluations and compare scores at matched clean ID coverage."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_subset_cascade import threshold_at_budget
from shift_metrics import admission_mask, fingerprint

ID_SPLITS = {"resnet18": ("validation", 2500), "convnext": ("official_test", 10000)}
OOD_SIZE = 26032
ID_COVERAGES = (.05, .10, .25, .50)
METHODS = {
    "resnet18": {("fine100", name) for name in ("softmax", "temperature", "sdm_adaptor_centroid", "sdm_adaptor_lower")}
    | {("coarse20", name) for name in ("softmax", "temperature", "sdm_adaptor_centroid", "sdm_adaptor_lower")},
    "convnext": {(track, name) for track in ("standard_25", "enlarged_100")
                 for name in ("softmax", "temperature", "sdm_identity")},
}


def auc(id_scores, ood_scores):
    """Count correctly ordered ID/OOD pairs and give half credit to ties."""
    pooled = np.concatenate((id_scores, ood_scores))
    _, ranks, counts = np.unique(pooled, return_inverse=True, return_counts=True)
    id_counts = np.bincount(ranks[:len(id_scores)], minlength=len(counts))
    ood_counts = counts - id_counts
    return float(np.dot(id_counts, np.cumsum(ood_counts) - .5 * ood_counts) / (len(id_scores) * len(ood_scores)))


def coverage_controls(id_scores, ood_scores):
    ordered = np.sort(id_scores)[::-1]
    controls = []
    for coverage in ID_COVERAGES:
        budget = round(coverage * len(id_scores))
        threshold = threshold_at_budget(id_scores, budget)
        expected = 0.
        if budget:
            # Random acceptance within the boundary score group attains the ID budget in expectation.
            # Keep the actual whole-tie operating point as a separate, deterministic comparison.
            boundary = ordered[budget - 1]
            above = int((id_scores > boundary).sum())
            tied = int((id_scores == boundary).sum())
            fraction = (budget - above) / tied
            expected = float((ood_scores > boundary).sum() + fraction * (ood_scores == boundary).sum())
        controls.append({
            "requested_id_coverage": coverage, "threshold": threshold,
            "id_admitted": int(admission_mask(id_scores, threshold).sum()),
            "ood_admitted": int(admission_mask(ood_scores, threshold).sum()),
            "randomized_boundary_expected_id_admitted": budget,
            "randomized_boundary_expected_ood_admitted": expected,
        })
    return controls


def index_metrics(rows):
    lookup = {(row["condition"], row["track"], row["method"]): row for row in rows}
    if len(rows) != len(lookup):
        raise ValueError("Duplicate evaluation metrics")
    return lookup


def verify_population(clean, ood, id_size):
    for name, expected in (("logits", (id_size, 100)), ("targets", (id_size,))):
        if clean[name].shape != expected:
            raise ValueError(f"Unexpected clean population in {name}")
    if (ood["logits"].shape != (OOD_SIZE, 100) or "targets" in ood
            or not np.array_equal(ood["dataset_indices"], np.arange(OOD_SIZE))
            or ood["svhn_digit_labels"].shape != (OOD_SIZE,)):
        raise ValueError("Expected the full SVHN test split with audit-only digit labels")


def read_mask(arrays, key, length):
    score = arrays[key + "__confidence"]
    mask = arrays[key + "__admitted"]
    if (score.shape != (length,) or mask.shape != score.shape or mask.dtype != np.bool_
            or not np.isfinite(score).all() or np.any((score < 0) | (score > 1))):
        raise ValueError(f"Invalid score or admission mask for {key}")
    return score, mask


def audit_model(folder, backbone):
    names = ("frozen_fit.json", "experiment_metadata.json", "matched_shift_metrics.csv",
             "clean_outputs.npz", "svhn_ood_outputs.npz")
    paths = {name: folder / name for name in names}
    frozen, complete = (json.loads(paths[name].read_text()) for name in names[:2])
    id_split, id_size = ID_SPLITS[backbone]
    if (frozen.get("status") != "running" or complete.get("status") != "complete_benchmark"
            or {**frozen, "status": "complete_benchmark"} != complete
            or complete["mode"] != "benchmark" or complete["eval_split"] != id_split
            or complete["corruptions"] or complete["replayed_calibration_examples"] != 16):
        raise ValueError(f"Expected a complete clean/SVHN benchmark from a frozen checkpoint: {folder.name}")
    with paths["matched_shift_metrics.csv"].open(newline="") as stream:
        metrics = index_metrics(list(csv.DictReader(stream)))
    if set(metrics) != {(condition, track, method) for condition in ("clean", "svhn_ood")
                        for track, method in METHODS[backbone]}:
        raise ValueError(f"Unexpected policy matrix for {backbone}")

    policies = []
    with np.load(paths["clean_outputs.npz"], allow_pickle=False) as clean, \
            np.load(paths["svhn_ood_outputs.npz"], allow_pickle=False) as ood:
        verify_population(clean, ood, id_size)
        for track, method in sorted(METHODS[backbone]):
            key = f"{track}__{method}"
            id_scores, clean_admitted = read_mask(clean, key, id_size)
            ood_scores, ood_admitted = read_mask(ood, key, OOD_SIZE)
            clean_metrics = metrics["clean", track, method]
            ood_metrics = metrics["svhn_ood", track, method]
            id_count, ood_count = int(clean_admitted.sum()), int(ood_admitted.sum())
            auroc = auc(id_scores, ood_scores)
            if (id_count != int(clean_metrics["admitted"]) or ood_count != int(ood_metrics["admitted"])
                    or not np.isclose(float(ood_metrics["ood_false_admission_rate"]), ood_count / OOD_SIZE)
                    or not np.isclose(float(ood_metrics["id_vs_ood_auroc"]), auroc)
                    or ood_metrics["full_coverage_accuracy"] or ood_metrics["accepted_accuracy"]
                    or any(row["checkpoint_sha256"] != complete["checkpoint_sha256"] or row["backbone"] != backbone
                           for row in (clean_metrics, ood_metrics))):
                raise ValueError(f"Evaluation metrics do not match per-image evidence for {backbone}/{key}")
            policies.append({
                "track": track, "method": method, "classes": int(clean_metrics["classes"]),
                "id_admitted": id_count, "ood_admitted": ood_count, "id_vs_ood_auroc": auroc,
                "id_coverage_controls": coverage_controls(id_scores, ood_scores),
            })
    return {
        "backbone": backbone, "id_split": id_split, "id_count": id_size, "ood_count": OOD_SIZE,
        "checkpoint_sha256": complete["checkpoint_sha256"],
        "sdm_variant": complete["sdm_variant"],
        "replayed_training_examples": complete["replayed_calibration_examples"],
        "artifacts": {name: fingerprint(file) for name, file in paths.items()},
        "policies": policies,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resnet", type=Path, required=True)
    parser.add_argument("--convnext", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [audit_model(folder, model) for model, folder in
               (("resnet18", args.resnet), ("convnext", args.convnext))]
    with args.output.open("x") as stream:
        json.dump({"ood_split": "svhn_test", "results": results}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
