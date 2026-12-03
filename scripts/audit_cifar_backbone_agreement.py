"""Measure agreement between frozen ConvNeXt and ResNet on paired CIFAR-100-C predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_cifar_class_shift import prepare_replay, replay_slice
from audit_cifar_corruption_grid import merge_receipts
from audit_cifar_corruption_slices import official_test_labels, validate_population
from audit_id_one_epoch import accepted_counts, top_count_errors
from shift_metrics import fingerprint


def compare_agreement(labels, predictions, resnet, admitted, confidence, superclass_by_class):
    correct = predictions == labels
    masks = {
        "fine_agreement": admitted & (predictions == resnet),
        "superclass_agreement": admitted & (superclass_by_class[predictions] == superclass_by_class[resnet]),
    }
    rows = {"baseline": accepted_counts(admitted, correct)}
    for name, selected in masks.items():
        errors = []
        for label in np.unique(predictions[admitted]):
            members = admitted & (predictions == label)
            errors.append(top_count_errors(confidence[members], correct[members], int(selected[members].sum())))
        rows[name] = {
            **accepted_counts(selected, correct),
            "matched_sdm_confidence_errors": {
                field: sum(row[field] for row in errors) for field in ("expected_errors", "min_errors", "max_errors")
            },
        }
    rows["both_backbones_wrong"] = int((admitted & ~correct & (resnet != labels)).sum())
    return rows


def read_resnet_predictions(path, labels):
    with np.load(path, allow_pickle=False) as arrays:
        validate_population(arrays, labels)
        logits = arrays["logits"]
        if logits.shape != (len(labels), 100) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid ResNet logits in {path.name}")
        predictions = logits.argmax(axis=1)
        if not np.array_equal(predictions, arrays["fine100__softmax__prediction"]):
            raise ValueError(f"ResNet top-1 predictions differ in {path.name}")
    return predictions


def report(run, data, convnext_folders, resnet_folders, convnext_grid, resnet_grid, class_shift, device):
    replay = prepare_replay(run, data, convnext_folders, convnext_grid, device)
    previous = json.loads(class_shift.read_text())
    if replay.rules != previous["rules"] or any(value != previous[key] for key, value in replay.identity.items()):
        raise ValueError("Replayed calibration differs from the published class-specific report")

    test_file = data / "cifar100/cifar-100-python/test"
    fine, coarse = official_test_labels(test_file)
    _, first = np.unique(fine, return_index=True)
    superclass_by_class = coarse[first]
    if not np.array_equal(superclass_by_class[fine], coarse):
        raise ValueError("Fine classes must map consistently to test superclasses")
    resnet = merge_receipts(resnet_folders, "resnet18", fine, coarse)
    published = json.loads(resnet_grid.read_text())
    if resnet != published["results"][0] or fingerprint(test_file) != published["test_file_sha256"]:
        raise ValueError("Input exports do not reproduce the published ResNet grid")
    folders = {
        f"{name}_s{severity}": folder
        for folder, receipt in zip(resnet_folders, resnet["receipts"], strict=True)
        for name in receipt["families"] for severity in receipt["severities"]
    }

    conditions = {}
    for condition, folder in replay.inputs:
        if condition == "clean":
            continue
        path = folder / f"{condition}_outputs.npz"
        predictions, scores, masks = replay_slice(replay.experiment, replay.rules, path)
        second_predictions = read_resnet_predictions(folders[condition] / path.name, fine)
        conditions[condition] = {}
        for track, admitted in masks.items():
            row = compare_agreement(fine, predictions, second_predictions, admitted, scores[track][0],
                                    superclass_by_class)
            if row["baseline"] != previous["conditions"][condition][track]["frozen_local_sdm"]:
                raise ValueError(f"Original class-specific admissions changed in {condition} {track}")
            conditions[condition][track] = row
    return {
        "convnext_checkpoint_sha256": replay.identity["checkpoint_sha256"],
        "resnet_checkpoint_sha256": resnet["checkpoint_sha256"],
        "convnext_grid_sha256": fingerprint(convnext_grid),
        "resnet_grid_sha256": fingerprint(resnet_grid),
        "class_specific_report_sha256": fingerprint(class_shift),
        "test_file_sha256": published["test_file_sha256"],
        "examples_per_condition": len(fine),
        "conditions": conditions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--convnext", nargs="+", type=Path, required=True)
    parser.add_argument("--resnet", nargs="+", type=Path, required=True)
    parser.add_argument("--convnext-grid", type=Path, required=True)
    parser.add_argument("--resnet-grid", type=Path, required=True)
    parser.add_argument("--class-shift", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = report(args.run, args.data, args.convnext, args.resnet, args.convnext_grid,
                     args.resnet_grid, args.class_shift, args.device)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
