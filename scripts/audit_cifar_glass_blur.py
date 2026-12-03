"""Trace frozen class-specific SDM errors from clean CIFAR-100 to glass blur."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_cifar_class_shift import freeze_rules, replay_slice
from audit_cifar_corruption_slices import SEVERITIES, official_test_labels, validate_population
from audit_id_one_epoch import accepted_counts
from evaluate_matched_shift import FrozenExperiment, read_arrays
from resume_cifar_corruption_run import cache_exact_neighbors
from shift_metrics import fingerprint


def counts_by_predicted_class(predictions, correct, admitted):
    predicted_counts = np.bincount(predictions)
    admitted_counts = np.bincount(predictions[admitted], minlength=len(predicted_counts))
    correct_counts = np.bincount(predictions[admitted & correct], minlength=len(predicted_counts))
    return [
        {"predicted_class": int(label), "predicted": int(predicted_counts[label]),
         "admitted": int(admitted_counts[label]), "correct_admitted": int(correct_counts[label])}
        for label in np.flatnonzero(admitted_counts)
    ]


def paired_counts(labels, superclass_by_class, clean_predictions, clean_admitted,
                  shifted_predictions, shifted_admitted):
    clean_correct = clean_predictions == labels
    shifted_correct = shifted_predictions == labels
    changed = clean_predictions != shifted_predictions
    wrong = shifted_admitted & ~shifted_correct
    cohort = {
        "clean_correct_prediction_flipped": clean_correct & changed,
        "clean_wrong_prediction_retained": ~clean_correct & ~changed,
        "clean_wrong_prediction_changed": ~clean_correct & changed,
        "clean_correct_prediction_retained": clean_correct & ~changed,
    }
    transitions = Counter(zip(labels[wrong].tolist(), shifted_predictions[wrong].tolist(), strict=True))
    return {
        "full_correct": int(shifted_correct.sum()),
        "admitted": accepted_counts(shifted_admitted, shifted_correct),
        "admitted_errors_within_superclass": int((wrong & (
            superclass_by_class[labels] == superclass_by_class[shifted_predictions]
        )).sum()),
        "admissions_by_predicted_class": counts_by_predicted_class(
            shifted_predictions, shifted_correct, shifted_admitted
        ),
        "shared_with_clean_admissions": accepted_counts(shifted_admitted & clean_admitted, shifted_correct),
        "new_admissions": accepted_counts(shifted_admitted & ~clean_admitted, shifted_correct),
        "admissions_by_prediction_transition": {
            name: accepted_counts(shifted_admitted & mask, shifted_correct) for name, mask in cohort.items()
        },
        "admitted_errors_by_true_and_predicted_class": [
            {"true_class": actual, "predicted_class": predicted, "errors": count}
            for (actual, predicted), count in sorted(transitions.items())
        ],
    }


def report(run, data, clean_receipt, blur_receipt, verified_grid, class_shift, device):
    previous = json.loads(class_shift.read_text())
    grid = json.loads(verified_grid.read_text())
    test_file = data / "cifar100/cifar-100-python/test"
    labels, coarse = official_test_labels(test_file)
    _, first_indices = np.unique(labels, return_index=True)
    superclass_by_class = coarse[first_indices]
    if not np.array_equal(superclass_by_class[labels], coarse):
        raise ValueError("Fine classes must map consistently to test superclasses")
    if fingerprint(verified_grid) != previous["verified_grid_sha256"] or fingerprint(test_file) != grid["test_file_sha256"]:
        raise ValueError("Class-specific report, corruption grid and official test file must agree")

    experiment = FrozenExperiment("convnext", run, data, device).freeze()
    fit = experiment.describe()
    artifacts = {Path(path).name: value for path, value in fit["fit_identity"].items()}
    if (fit["checkpoint_sha256"] != previous["checkpoint_sha256"]
            or fit["metric_source_sha256"] != previous["metric_source_sha256"]
            or artifacts != previous["calibration_artifacts_sha256"]):
        raise ValueError("Calibration inputs differ from the class-specific replay")
    calibration = read_arrays(run / "calibration_enlarged_outputs.npz")
    rules = freeze_rules(experiment, calibration, read_arrays(run / "split_indices.npz")["standard"])
    if rules != previous["rules"]:
        raise ValueError("Regenerated class-specific rules differ from the published fit")
    experiment.ns["exact_squared_l2_neighbors"] = cache_exact_neighbors(experiment.ns)

    verified = grid["results"][0]
    blur_files = next(receipt["artifacts"] for receipt in verified["receipts"] if "glass_blur" in receipt["families"])
    expected = {**blur_files, "clean_outputs.npz": verified["anchors"]["clean_outputs.npz"]}

    def replay(root, condition):
        path = root / f"{condition}_outputs.npz"
        if fingerprint(path) != expected[path.name]:
            raise ValueError(f"{path.name} differs from the verified grid")
        with np.load(path, allow_pickle=False) as arrays:
            validate_population(arrays, labels)
        predictions, _, masks = replay_slice(experiment, rules, path)
        for track, mask in masks.items():
            if accepted_counts(mask, predictions == labels) != previous["conditions"][condition][track]["frozen_local_sdm"]:
                raise ValueError(f"{condition} {track} differs from the class-specific replay")
        return predictions, masks

    clean_predictions, clean_masks = replay(clean_receipt, "clean")
    errors_by_image = {track: np.zeros(len(labels), dtype=np.uint8) for track in rules}
    rows = {}
    for severity in SEVERITIES:
        condition = f"glass_blur_s{severity}"
        predictions, masks = replay(blur_receipt, condition)
        rows[condition] = {}
        for track, mask in masks.items():
            rows[condition][track] = paired_counts(
                labels, superclass_by_class, clean_predictions, clean_masks[track], predictions, mask
            )
            errors_by_image[track] += mask & (predictions != labels)
    return {
        "class_specific_report_sha256": fingerprint(class_shift),
        "verified_grid_sha256": fingerprint(verified_grid),
        "test_file_sha256": grid["test_file_sha256"],
        "examples_per_condition": len(labels),
        "clean_admissions_by_predicted_class": {
            track: counts_by_predicted_class(clean_predictions, clean_predictions == labels, mask)
            for track, mask in clean_masks.items()
        },
        "glass_blur": rows,
        "image_error_recurrence": {
            track: np.bincount(counts, minlength=len(SEVERITIES) + 1).tolist()
            for track, counts in errors_by_image.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--clean-receipt", type=Path, required=True)
    parser.add_argument("--blur-receipt", type=Path, required=True)
    parser.add_argument("--verified-grid", type=Path, required=True)
    parser.add_argument("--class-shift", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = report(args.run, args.data, args.clean_receipt, args.blur_receipt,
                     args.verified_grid, args.class_shift, args.device)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
