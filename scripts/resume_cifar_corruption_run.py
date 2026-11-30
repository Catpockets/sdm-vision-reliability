"""Resume a frozen CIFAR corruption benchmark after its original worker has stopped."""

import argparse
import fcntl
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from audit_cifar_corruption_slices import audited_policy, official_test_labels, validate_population
from audit_cifar_far_ood import METHODS, index_metrics
from evaluate_matched_shift import CORRUPTIONS, CorruptionSlice, FrozenExperiment, infer, summarize


def condition_grid(receipt):
    families, severities = receipt["corruptions"], receipt["severities"]
    if (receipt["mode"] != "benchmark" or receipt["status"] != "running" or not families
            or len(families) != len(set(families)) or not set(families).issubset(CORRUPTIONS)
            or not severities or len(severities) != len(set(severities))
            or not set(severities).issubset(range(1, 6))):
        raise ValueError("Expected a running frozen benchmark with a valid corruption grid")
    return [(family, severity, f"{family}_s{severity}") for family in families for severity in severities]


def valid_saved_slice(folder, condition, policies, records, fine, coarse):
    if any((condition, *key) not in records for key in policies):
        return False
    try:
        with (folder / f"{condition}_outputs.npz").open("rb") as stream, \
                np.load(stream, allow_pickle=False) as arrays:
            validate_population(arrays, fine)
            for track, method in policies:
                labels = coarse if track == "coarse20" else fine
                audited_policy(arrays, f"{track}__{method}", labels, records[condition, track, method])
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return False
    return True


def save_condition(folder, condition, arrays, individual, rows):
    target = folder / f"{condition}_outputs.npz"
    temporary = target.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays, **individual)
    temporary.replace(target)
    metrics = folder / "matched_shift_metrics.csv"
    temporary = metrics.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(metrics)


def continue_run(backbone, run, data, output, device, batch_size):
    completed = output / "experiment_metadata.json"
    if completed.exists():
        raise FileExistsError("This benchmark already has a completion receipt")
    frozen = json.loads((output / "frozen_fit.json").read_text())
    grid = condition_grid(frozen)
    source = json.loads((data / "CIFAR-100-C/SOURCE.json").read_text())
    if source != frozen["corruption_source"]:
        raise ValueError("Prepared CIFAR-100-C source differs from the frozen run")
    fine, coarse = official_test_labels(data / "cifar100/cifar-100-python/test")
    existing = pd.read_csv(output / "matched_shift_metrics.csv", dtype=str, keep_default_na=False)
    records = index_metrics(existing.to_dict("records"))
    valid_conditions = {"clean", "svhn_ood", *(condition for _, _, condition in grid)}
    policies = sorted(METHODS[backbone])
    for (condition, track, method), row in records.items():
        if (condition not in valid_conditions or (track, method) not in policies
                or row["checkpoint_sha256"] != frozen["checkpoint_sha256"] or row["backbone"] != backbone):
            raise ValueError("Saved result does not belong to this run")
    for condition in ("clean", "svhn_ood"):
        if (not (output / f"{condition}_outputs.npz").is_file()
                or any((condition, *key) not in records for key in policies)):
            raise ValueError("Resume requires the completed clean and SVHN anchors")

    experiment = FrozenExperiment(backbone, run, data, device, "benchmark").freeze()
    current = experiment.describe()
    for key, value in current.items():
        if key != "frozen_at" and json.loads(json.dumps(value)) != frozen.get(key):
            raise ValueError(f"Restored frozen policy disagrees on {key}")

    for family, severity, condition in grid:
        if valid_saved_slice(output, condition, policies, records, fine, coarse):
            print(f"Verified saved {condition}", flush=True)
            continue
        dataset = CorruptionSlice(data / "CIFAR-100-C", family, severity, experiment.transform)
        indices = np.arange(len(dataset))
        loader = DataLoader(Subset(dataset, indices), batch_size=batch_size)
        arrays = infer(experiment.model, loader, device, backbone)
        arrays["dataset_indices"] = indices
        validate_population(arrays, fine)
        base = {"backbone": backbone, "checkpoint_sha256": frozen["checkpoint_sha256"],
                "seed": experiment.config["seed"], "eval_split": experiment.eval_split,
                "mode": "benchmark", "metric_definition": frozen["metric_definition"]}
        rows, scores = summarize(experiment, experiment.methods(arrays), arrays["targets"], condition, base)
        records.update(index_metrics(rows))
        save_condition(output, condition, arrays, scores, list(records.values()))
        print(f"Completed {condition} images {len(indices)}", flush=True)
    temporary = completed.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({**frozen, "status": "complete_benchmark"}, indent=2) + "\n")
    temporary.replace(completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=tuple(METHODS))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    lock = args.output_dir / ".corruption-resume.lock"
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A recovery worker already holds this benchmark lock") from error
        continue_run(args.backbone, args.run_dir, args.data_root, args.output_dir,
                     torch.device(args.device), args.batch_size)



if __name__ == "__main__":
    main()
