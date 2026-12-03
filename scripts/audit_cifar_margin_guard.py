"""Replay clean-calibrated confidence and logit-margin guards on CIFAR-100-C."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_cifar_class_shift import prepare_replay, replay_slice
from audit_id_one_epoch import accepted_counts
from evaluate_class_local_sdm import local_admitted
from evaluate_subset_cascade import threshold_at_budget
from shift_metrics import fingerprint

RETENTION_PERCENTAGES = (90, 75)


def logit_margin(logits):
    runners_up = np.partition(logits, logits.shape[1] - 2, axis=1)[:, -2]
    return logits.max(axis=1) - runners_up


def fit_guard(predictions, admitted, scores, classes, retention):
    cutoffs = []
    targets = []
    for label in range(classes):
        values = scores[admitted & (predictions == label)]
        target = (len(values) * retention + 50) // 100
        cutoffs.append(threshold_at_budget(values, target))
        targets.append(target)
    return cutoffs, targets


def guarded_admissions(predictions, admitted, scores, cutoffs):
    cutoff_by_class = np.array([np.inf if threshold is None else threshold for threshold in cutoffs])
    return admitted & (scores >= cutoff_by_class[predictions])


def freeze_guards(experiment, calibration, standard_ids, rules):
    masks = {
        "standard_25": np.isin(calibration["dataset_indices"], standard_ids),
        "enlarged_100": np.ones(len(calibration["targets"]), dtype=bool),
    }
    classes = calibration["logits"].shape[1]
    guards = {}
    for name, track in experiment.tracks.items():
        cohort = masks[name]
        predictions = calibration["predictions"][cohort]
        correct = predictions == calibration["targets"][cohort]
        confidence = track["probabilities"][np.arange(len(predictions)), predictions]
        admitted = local_admitted(predictions, track["q_prime"], confidence, rules[name]["gates"])
        tracks = {}
        for method, scores in (("logit_margin", logit_margin(calibration["logits"][cohort])),
                               ("sdm_confidence", confidence)):
            for retention in RETENTION_PERCENTAGES:
                cutoffs, targets = fit_guard(predictions, admitted, scores, classes, retention)
                selected = guarded_admissions(predictions, admitted, scores, cutoffs)
                tracks[f"{method}_{retention}"] = {
                    "method": method,
                    "calibration_retention_percent": retention,
                    "calibration_target_by_class": targets,
                    "calibration_realized_by_class": np.bincount(predictions[selected], minlength=classes).tolist(),
                    "calibration_admissions": accepted_counts(selected, correct),
                    "cutoffs": cutoffs,
                }
        guards[name] = tracks
    return guards


def report(run, data, folders, verified_grid, class_shift, device):
    replay = prepare_replay(run, data, folders, verified_grid, device)
    previous = json.loads(class_shift.read_text())
    if replay.rules != previous["rules"] or any(value != previous[key] for key, value in replay.identity.items()):
        raise ValueError("Replayed calibration differs from the published class-specific report")
    guards = freeze_guards(replay.experiment, replay.calibration, replay.standard_ids, replay.rules)
    conditions = {}
    for condition, folder in replay.inputs:
        path = folder / f"{condition}_outputs.npz"
        predictions, archived_scores, masks = replay_slice(replay.experiment, replay.rules, path)
        correct = predictions == replay.labels
        with np.load(path, allow_pickle=False) as arrays:
            margin = logit_margin(arrays["logits"])
        conditions[condition] = {}
        for name, policies in guards.items():
            admitted = masks[name]
            baseline = accepted_counts(admitted, correct)
            if baseline != previous["conditions"][condition][name]["frozen_local_sdm"]:
                raise ValueError(f"Original class-specific admissions changed in {condition} {name}")
            confidence = archived_scores[name][0]
            rows = {}
            for policy, guard in policies.items():
                scores = margin if guard["method"] == "logit_margin" else confidence
                selected = guarded_admissions(predictions, admitted, scores, guard["cutoffs"])
                rows[policy] = accepted_counts(selected, correct)
            conditions[condition][name] = {"baseline": baseline, **rows}
    return {**replay.identity, "class_specific_report_sha256": fingerprint(class_shift),
            "guards": guards, "conditions": conditions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--convnext", nargs="+", type=Path, required=True)
    parser.add_argument("--verified-grid", type=Path, required=True)
    parser.add_argument("--class-shift", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = report(args.run, args.data, args.convnext, args.verified_grid, args.class_shift, args.device)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
