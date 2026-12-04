"""Recheck class-specific SDM under nested draws from archived calibration pools."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_archived_selection import RUN_SUFFIX
from audit_calibration_draws import DRAW_BUDGETS, DRAW_SEEDS, MIN_LOCAL_SUPPORT, balanced_draws, evaluate_draw
from audit_id_one_epoch import read_csv, replay_calibration
from shift_metrics import fingerprint, metric_functions

DATASETS = ("fashion_mnist", "emnist_balanced")


def read_exports(root, baseline):
    if any(fingerprint(root / name) != digest for name, digest in baseline["artifacts"].items()):
        raise ValueError(f"Original calibration or test artifacts changed for {baseline['dataset']}")
    with np.load(root / "calibration_outputs.npz", allow_pickle=False) as exported:
        calibration = {key: exported[key] for key in ("logits", "targets", "predictions", "dataset_indices", "embeddings")}
    with np.load(root / "reference_outputs.npz", allow_pickle=False) as exported:
        reference = {key: exported[key] for key in ("embeddings", "targets", "predictions")}
    with np.load(root / "test_outputs.npz", allow_pickle=False) as exported:
        test = {key: exported[key] for key in ("logits", "targets", "predictions")}
    with np.load(root / "split_indices.npz", allow_pickle=False) as splits:
        standard = np.flatnonzero(np.isin(calibration["dataset_indices"], splits["standard"]))

    metadata = json.loads((root / "experiment_metadata_full.json").read_text())
    normalization = (baseline["recorded_embedding_mean"], baseline["recorded_embedding_sample_std"])
    distances, q = replay_calibration(baseline["dataset"], torch.device(metadata["config"]["device"]),
                                      reference, calibration, normalization)
    calibration.pop("embeddings")
    calibration.update(nearest_distance_squared=distances, q=q)
    rows = read_csv(root / "test_individual_results_full.csv.gz")
    for key in ("nearest_distance_squared", "q"):
        test[key] = np.array([float(row[key]) for row in rows], dtype=np.float32)
    return calibration, test, standard, metadata["class_names"]


def verify_original(namespace, calibration, test, standard, class_names, shared, local):
    for track, ids in (("standard_25", standard), ("enlarged_100", np.arange(len(calibration["targets"])))):
        row, _ = evaluate_draw(namespace, calibration, test, ids, None, class_specific=True)
        observed = row["class_specific_selection"]
        expected = local["tracks"][track]
        named_gates = {class_names[int(label)]: gate for label, gate in observed["gates"].items()}
        if (named_gates != expected["supported_classes"]
                or observed["calibration_admitted"] != expected["calibration_admissions"]["admitted"]
                or any(observed[key] != expected[key] for key in
                       ("test_sdm", "test_frozen_temperature", "test_exact_count_temperature"))
                or row["test_sdm"] != shared["matched_selection"][track]["test_sdm"]):
            raise ValueError(f"Original {shared['dataset']} {track} admissions or class gates changed")


def report(campaign, verified_archive, verified_local):
    original = json.loads(verified_archive.read_text())
    local = json.loads(verified_local.read_text())
    original_sha = fingerprint(verified_archive)
    if local["archived_matches_sha256"] != original_sha or local["minimum_class_calibration_support"] != MIN_LOCAL_SUPPORT:
        raise ValueError("Original shared and class-specific reports describe different protocols")
    shared_by_dataset = {row["dataset"]: row for row in original["results"]}
    local_by_dataset = {row["dataset"]: row for row in local["results"]}
    namespace = metric_functions()
    results = []
    for dataset in DATASETS:
        print(f"Replaying {dataset}", flush=True)
        shared = shared_by_dataset[dataset]
        root = campaign / "runs" / "datasets" / dataset / RUN_SUFFIX
        calibration, test, standard, names = read_exports(root, shared)
        verify_original(namespace, calibration, test, standard, names, shared, local_by_dataset[dataset])
        draws = {str(budget): [] for budget in DRAW_BUDGETS}
        for seed in DRAW_SEEDS:
            for budget, ids in balanced_draws(calibration["targets"], seed).items():
                row, _ = evaluate_draw(namespace, calibration, test, ids, seed, class_specific=True)
                draws[str(budget)].append(row)
        results.append({
            "dataset": dataset,
            "class_names": names,
            "test_examples": len(test["targets"]),
            "calibration_signal_sha256": {
                key: sha256(calibration[key].astype("<f4").tobytes()).hexdigest()
                for key in ("nearest_distance_squared", "q")
            },
            "draws_by_budget": draws,
        })
    return {
        "archived_matches_sha256": original_sha,
        "class_specific_archive_sha256": fingerprint(verified_local),
        "minimum_class_calibration_support": MIN_LOCAL_SUPPORT,
        "draw_budgets": list(DRAW_BUDGETS),
        "draw_seeds": list(DRAW_SEEDS),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--verified-archive", type=Path, required=True)
    parser.add_argument("--verified-local", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = report(args.campaign, args.verified_archive, args.verified_local)
    with args.output.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
