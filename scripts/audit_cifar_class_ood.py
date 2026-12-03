"""Replay frozen CIFAR class-specific admissions on the official SVHN test set."""

import argparse
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import SVHN

from audit_cifar_class_shift import prepare_replay, replay_slice
from audit_cifar_corruption_slices import validate_population
from audit_cifar_far_ood import OOD_SIZE, verify_population
from audit_id_one_epoch import accepted_counts
from evaluate_class_local_sdm import matched_temperature_admitted
from shift_metrics import fingerprint


def expected_at_clean_count(clean_scores, clean_correct, ood_scores, count):
    """At a fixed clean count, include a uniform fraction of the boundary tie."""
    if count == 0:
        return 0.0, 0.0
    boundary = np.partition(clean_scores, len(clean_scores) - count)[len(clean_scores) - count]
    above = clean_scores > boundary
    tied = clean_scores == boundary
    fraction = (count - above.sum()) / tied.sum()
    return (
        float((above & ~clean_correct).sum() + fraction * (tied & ~clean_correct).sum()),
        float((ood_scores > boundary).sum() + fraction * (ood_scores == boundary).sum()),
    )


def matched_diagnostic(clean_predictions, clean_correct, clean_scores, ood_predictions, ood_scores, target, *, ood_name="svhn"):
    expected_errors = expected_false_admissions = 0.0
    for label in np.unique(clean_predictions[target]):
        clean = clean_predictions == label
        ood = ood_predictions == label
        count = int((target & clean).sum())
        errors, false_admissions = expected_at_clean_count(
            clean_scores[clean], clean_correct[clean], ood_scores[ood], count
        )
        expected_errors += errors
        expected_false_admissions += false_admissions
    return {
        "clean_admitted": int(target.sum()),
        "expected_clean_errors": expected_errors,
        f"expected_{ood_name}_false_admissions": expected_false_admissions,
    }


def evaluate_track(track, rule, clean_replay, ood_replay, labels, *, ood_name="svhn"):
    clean_predictions, clean_scores, clean_masks = clean_replay
    ood_predictions, ood_scores, ood_masks = ood_replay
    clean_correct = clean_predictions == labels
    clean_sdm, clean_shared, clean_temperature, clean_global, _ = clean_scores[track]
    ood_sdm, ood_shared, ood_temperature, ood_global, _ = ood_scores[track]
    matches = rule["calibration_temperature_matches"]
    clean_matched = matched_temperature_admitted(clean_predictions, clean_temperature, matches)
    ood_matched = matched_temperature_admitted(ood_predictions, ood_temperature, matches)
    frozen = {}
    for name, clean_mask, ood_mask in (
        ("shared_sdm", clean_shared, ood_shared),
        ("class_specific_sdm", clean_masks[track], ood_masks[track]),
        ("class_matched_temperature", clean_matched, ood_matched),
        ("global_temperature", clean_global, ood_global),
    ):
        classes, counts = np.unique(ood_predictions[ood_mask], return_counts=True)
        frozen[name] = {
            "clean": accepted_counts(clean_mask, clean_correct),
            f"{ood_name}_false_admissions": int(ood_mask.sum()),
            f"{ood_name}_false_admissions_by_cifar_prediction": dict(zip(classes.astype(str), counts.tolist(), strict=True)),
        }
    diagnostic = {}
    for name, clean_score, ood_score in (
        ("sdm_confidence", clean_sdm, ood_sdm),
        ("temperature", clean_temperature, ood_temperature),
    ):
        diagnostic[name] = matched_diagnostic(
            clean_predictions, clean_correct, clean_score, ood_predictions, ood_score, clean_masks[track], ood_name=ood_name
        )
    return {"frozen": frozen, "retrospective_at_class_specific_clean_counts": diagnostic}


def report(run, data, folders, verified_grid, verified_ood, class_shift, device):
    replay = prepare_replay(run, data, folders, verified_grid, device)
    previous = json.loads(class_shift.read_text())
    if replay.rules != previous["rules"] or any(value != previous[key] for key, value in replay.identity.items()):
        raise ValueError("Replayed calibration differs from the published class-specific report")
    ood_report = json.loads(verified_ood.read_text())
    source = next(row for row in ood_report["results"] if row["backbone"] == "convnext")
    if source["checkpoint_sha256"] != replay.identity["checkpoint_sha256"]:
        raise ValueError("Far-OOD checkpoint differs from the class-specific checkpoint")
    clean_path, ood_path = (folders[0] / name for name in ("clean_outputs.npz", "svhn_ood_outputs.npz"))
    if any(fingerprint(path) != source["artifacts"][path.name] for path in (clean_path, ood_path)):
        raise ValueError("Clean and SVHN exports differ from the published far-OOD audit")

    svhn_root = data / "datasets/svhn"
    digit_labels = SVHN(svhn_root, split="test", download=False).labels
    with np.load(clean_path, allow_pickle=False) as clean, np.load(ood_path, allow_pickle=False) as ood:
        verify_population(clean, ood, len(replay.labels))
        validate_population(clean, replay.labels)
        if not np.array_equal(digit_labels, ood["svhn_digit_labels"]):
            raise ValueError("SVHN digit labels differ from the official test order")
    clean_replay = replay_slice(replay.experiment, replay.rules, clean_path)
    ood_replay = replay_slice(replay.experiment, replay.rules, ood_path)
    tracks = {}
    prior_policies = {(row["track"], row["method"]): row for row in source["policies"]}
    for track, rule in replay.rules.items():
        result = evaluate_track(track, rule, clean_replay, ood_replay, replay.labels)
        frozen = result["frozen"]
        for name, earlier in (("class_specific_sdm", "frozen_local_sdm"),
                              ("class_matched_temperature", "frozen_class_matched_temperature")):
            if frozen[name]["clean"] != previous["conditions"]["clean"][track][earlier]:
                raise ValueError(f"Clean {track} {name} admissions changed")
        for name, earlier in (("shared_sdm", "sdm_identity"), ("global_temperature", "temperature")):
            policy = prior_policies[track, earlier]
            if (frozen[name]["clean"]["admitted"], frozen[name]["svhn_false_admissions"]) != (
                policy["id_admitted"], policy["ood_admitted"]
            ):
                raise ValueError(f"Frozen {track} {name} differs from the published far-OOD result")
        tracks[track] = result
    return {
        **replay.identity,
        "far_ood_report_sha256": fingerprint(verified_ood),
        "class_specific_report_sha256": fingerprint(class_shift),
        "official_svhn_test_sha256": fingerprint(svhn_root / "test_32x32.mat"),
        "clean_examples": len(replay.labels),
        "svhn_examples": OOD_SIZE,
        "tracks": tracks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--convnext", nargs="+", type=Path, required=True)
    parser.add_argument("--verified-grid", type=Path, required=True)
    parser.add_argument("--verified-ood", type=Path, required=True)
    parser.add_argument("--class-shift", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = report(args.run, args.data, args.convnext, args.verified_grid, args.verified_ood,
                      args.class_shift, args.device)
    with args.output.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
