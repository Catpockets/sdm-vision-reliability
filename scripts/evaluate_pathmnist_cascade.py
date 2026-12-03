"""Replay compact-to-standard PathMNIST routing from saved held-out decisions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_subset_cascade import TRACKS, indexes_for_ids, summarize, verify_file
from shift_metrics import fingerprint

MODEL_SEEDS = (42, 43, 44)
CALIBRATION_SEEDS = (110, 111, 112)
METHODS = ("sdm_local_min10", "temperature_matched_min10", "temperature_retrospective_min10")


def load_model(folder, seed, compact):
    path = folder / "results.json"
    report = json.loads(path.read_text())
    if (report["train_seed"] != seed or report["train_per_class"] != 750
            or report.get("backbone", "standard") != ("compact" if compact else "standard")
            or report["calibration_seeds"] != list(CALIBRATION_SEEDS)
            or report["calibration_per_class"] != {"standard": 25, "enlarged": 50}
            or report["reference_per_class"] != 250 or report["epochs"] != 16):
        raise ValueError(f"Unexpected training or calibration plan in {folder.name}")
    verify_file(folder / "splits.npz", report["splits_sha256"])
    with np.load(folder / "splits.npz", allow_pickle=False) as raw:
        split = {name: raw[name] for name in ("evaluation", "excluded", "train", "reference", "source_pool", "target_pool")}
    if (split["excluded"].dtype != np.bool_ or split["excluded"].shape != split["evaluation"].shape
            or not (~split["excluded"]).any()
            or np.intersect1d(split["evaluation"], split["target_pool"]).size):
        raise ValueError(f"Invalid held-out split in {folder.name}")
    return report, split, {name: fingerprint(folder / name) for name in ("results.json", "splits.npz")}


def load_decisions(path, split, report, gates=()):
    evidence_hash = fingerprint(path)
    with np.load(path, allow_pickle=False) as raw:
        order = indexes_for_ids(raw["dataset_indices"], split["evaluation"])
        if len(raw["dataset_indices"]) != len(order):
            raise ValueError(f"Unexpected held-out population in {path.name}")
        values = {name: raw[name] for name in ("fine_labels", "predictions", "excluded", *gates)}
        if any(values[name].shape != order.shape for name in values):
            raise ValueError(f"Invalid held-out array size in {path.name}")
        values = {name: vector[order] for name, vector in values.items()}
    labels, predicted, excluded = (values[name] for name in ("fine_labels", "predictions", "excluded"))
    for field in (labels, predicted):
        if not np.issubdtype(field.dtype, np.integer) or np.any((field < 0) | (field > 8)):
            raise ValueError(f"Invalid PathMNIST class ID in {path.name}")
    eligible = ~split["excluded"]
    if (excluded.dtype != np.bool_ or not np.array_equal(excluded, split["excluded"])
            or int(eligible.sum()) != report["evaluation"]["examples"]
            or int(((labels == predicted) & eligible).sum()) != report["evaluation"]["correct_admitted"]
            or any(values[name].dtype != np.bool_ for name in gates)):
        raise ValueError(f"Saved decisions do not match the model receipt in {path.name}")
    return values, evidence_hash


def cascade_row(primary, fallback, labels, chosen, *, invoked):
    stats = summarize(primary, fallback, labels, chosen)
    delta = stats["gains_vs_fallback_only"] - stats["losses_vs_fallback_only"]
    accepted = stats.pop("primary_calls")
    return {
        "compact_invocations": invoked, "compact_accepted": accepted, **stats,
        "net_correct_vs_fallback_only": delta,
        "net_correct_vs_compact_only": stats["correct"] - int((primary == labels).sum()),
    }


def run(root, output):
    models = {}
    audit = {}
    cohort = None
    data_sha = None
    for compact, prefix in ((True, "compact-b750-s"), (False, "b750-s")):
        for seed in MODEL_SEEDS:
            folder = root / f"{prefix}{seed}"
            report, split, audit[folder.name] = load_model(folder, seed, compact)
            if cohort is None:
                cohort, data_sha = split, report["data_sha256"]
            if report["data_sha256"] != data_sha or any(
                not np.array_equal(split[name], cohort[name]) for name in cohort
            ):
                raise ValueError(f"Data or split mismatch in {folder.name}")
            models[compact, seed] = (folder, report, split)

    fallback_outputs = {}
    labels = None
    eligible = ~cohort["excluded"]
    for seed in MODEL_SEEDS:
        folder, report, split = models[False, seed]
        path = folder / "source-110.npz"
        values, audit[folder.name][path.name] = load_decisions(path, split, report)
        if labels is None:
            labels = values["fine_labels"]
        if not np.array_equal(labels, values["fine_labels"]):
            raise ValueError("Held-out labels disagree between fallback models")
        fallback_outputs[seed] = values["predictions"][eligible]

    rows = []
    for primary_seed in MODEL_SEEDS:
        folder, report, split = models[True, primary_seed]
        saved = {(row["origin"], row["calibration_seed"], row["track"], row["method"]): row
                 for row in report["rows"]}
        predictions = None
        decisions = {}
        for origin in ("source", "target"):
            for cal_seed in CALIBRATION_SEEDS:
                path = folder / f"{origin}-{cal_seed}.npz"
                names = tuple(f"{track}_{method}_admitted" for track in TRACKS for method in METHODS)
                values, audit[folder.name][path.name] = load_decisions(path, split, report, names)
                if predictions is None:
                    predictions = values["predictions"]
                if not np.array_equal(values["fine_labels"], labels) or not np.array_equal(values["predictions"], predictions):
                    raise ValueError(f"Held-out labels or predictions drifted across fits in {folder.name}")
                for track in TRACKS:
                    for method in METHODS:
                        key = origin, cal_seed, track, method
                        admitted = values[f"{track}_{method}_admitted"][eligible]
                        expected = saved[key]
                        if (int(admitted.sum()) != expected["admitted"]
                                or int((admitted & (predictions[eligible] == labels[eligible])).sum())
                                != expected["correct_admitted"]):
                            raise ValueError(f"Admission counts do not match the receipt in {folder.name}, {key}")
                        decisions[key] = admitted

        primary = predictions[eligible]
        targets = labels[eligible]
        for fallback_seed, secondary in fallback_outputs.items():
            pair = {"primary_seed": primary_seed, "fallback_seed": fallback_seed}
            for name, mask in (("compact_only", np.ones(len(targets), dtype=bool)),
                               ("standard_only", np.zeros(len(targets), dtype=bool))):
                rows.append({**pair, "origin": "", "calibration_seed": "", "track": "", "method": name,
                             "compact_accepted_delta_vs_sdm": None, "class_budget_l1_vs_sdm": None,
                             **cascade_row(primary, secondary, targets, mask,
                                           invoked=len(targets) if name == "compact_only" else 0)})
            for (origin, cal_seed, track, method), mask in decisions.items():
                sdm = decisions[origin, cal_seed, track, "sdm_local_min10"]
                class_delta = np.bincount(primary[mask], minlength=9) - np.bincount(primary[sdm], minlength=9)
                rows.append({**pair, "origin": origin, "calibration_seed": cal_seed, "track": track, "method": method,
                             "compact_accepted_delta_vs_sdm": int(class_delta.sum()),
                             "class_budget_l1_vs_sdm": int(np.abs(class_delta).sum()),
                             **cascade_row(primary, secondary, targets, mask, invoked=len(targets))})

    output.mkdir(parents=True, exist_ok=False)
    with (output / "cascade.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "inputs.json").write_text(json.dumps({"data_sha256": data_sha, "inputs": audit}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Directory with compact and standard evidence")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for the replay results")
    args = parser.parse_args()
    run(args.runs, args.output)


if __name__ == "__main__":
    main()
