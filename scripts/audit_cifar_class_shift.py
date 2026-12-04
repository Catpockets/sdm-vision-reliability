"""Replay calibration-frozen class-specific SDM over the verified CIFAR-100-C grid."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from audit_cifar_corruption_grid import FAMILIES, SEVERITIES, merge_receipts
from audit_cifar_corruption_slices import official_test_labels
from audit_cifar_far_ood import read_mask
from audit_id_one_epoch import accepted_counts, compare_matched_selection
from audit_subset_sdm_regions import cutoff_candidates
from evaluate_class_local_sdm import local_admitted, local_gates, match_by_predicted_class
from evaluate_matched_shift import FrozenExperiment, read_arrays, streamed_signals
from resume_cifar_corruption_run import cache_exact_neighbors
from shift_metrics import fingerprint

MINIMUM_SUPPORT = 20


@dataclass(frozen=True)
class PreparedReplay:
    experiment: FrozenExperiment
    calibration: dict[str, np.ndarray]
    standard_ids: np.ndarray
    rules: dict
    labels: np.ndarray
    inputs: list[tuple[str, Path]]
    identity: dict


def freeze_rules(experiment, calibration, standard_ids):
    namespace = experiment.ns
    classes = calibration["logits"].shape[1]
    labels = calibration["targets"]
    masks = {
        "standard_25": np.isin(calibration["dataset_indices"], standard_ids),
        "enlarged_100": np.ones(len(labels), dtype=bool),
    }
    tracks = {}
    for name, track in experiment.tracks.items():
        mask = masks[name]
        predictions = calibration["predictions"][mask]
        positions = np.arange(len(predictions))
        confidence = track["probabilities"][positions, predictions]
        candidates = cutoff_candidates(track["probabilities"], track["q_prime"], labels[mask],
                                       namespace["TARGET_ALPHA"], namespace["upstream_empirical_quantile"])
        gates = local_gates(candidates, classes, MINIMUM_SUPPORT)
        local_mask = local_admitted(predictions, track["q_prime"], confidence, gates)
        temperature = namespace["temperature_probabilities"](calibration["logits"][mask], track["temperature"])
        matches = match_by_predicted_class(predictions, temperature[positions, predictions], local_mask, classes)
        tracks[name] = {
            "gates": gates,
            "calibration_temperature_matches": matches,
            "calibration_local": accepted_counts(local_mask, predictions == labels[mask]),
        }
    return tracks


def eligible_by_score(predictions, confidence, gates):
    score_min = np.array([gate["score_min"] if gate is not None else np.inf for gate in gates])
    return confidence >= score_min[predictions]


def replay_slice(experiment, rules, path):
    namespace = experiment.ns
    with np.load(path, allow_pickle=False) as arrays:
        logits = arrays["logits"]
        predictions = logits.argmax(1)
        scores = {}
        candidate = np.zeros(len(predictions), dtype=bool)
        for name, rule in rules.items():
            key = f"{name}__sdm_identity"
            confidence, shared = read_mask(arrays, key, len(predictions))
            temperature, global_temperature = read_mask(arrays, f"{name}__temperature", len(predictions))
            for policy in (key, f"{name}__temperature"):
                if not np.array_equal(predictions, arrays[f"{policy}__prediction"]):
                    raise ValueError(f"Prediction alignment changed in {path.name}")
            possible = eligible_by_score(predictions, confidence, rule["gates"])
            candidate |= possible
            scores[name] = confidence, shared, temperature, global_temperature, possible
        candidate_ids = np.flatnonzero(candidate)
        if len(candidate_ids):
            query = namespace["normalize_embeddings"](arrays["embeddings"][candidate_ids])
            nearest, q = streamed_signals(namespace, query, predictions[candidate_ids])

    masks = {}
    for name, rule in rules.items():
        confidence, _, _, _, possible = scores[name]
        local_mask = np.zeros(len(predictions), dtype=bool)
        if possible.any():
            keep = possible[candidate_ids]
            ids = candidate_ids[keep]
            track = experiment.tracks[name]
            quantiles = namespace["conservative_distance_quantile"](nearest[keep], track["cdfs"])
            probabilities = namespace["sdm_activation"](logits[ids], q[keep], quantiles)
            replayed = probabilities[np.arange(len(ids)), predictions[ids]]
            # The archived scores set the confidence boundary. Require signal replay parity on every candidate.
            np.testing.assert_allclose(replayed, confidence[ids], rtol=1e-6, atol=1e-7,
                                       err_msg=f"{path.name} {name} SDM confidence replay")
            q_prime = namespace["rescaled_similarity"](q[keep], confidence[ids])
            local_mask[ids] = local_admitted(predictions[ids], q_prime, confidence[ids], rule["gates"])
        masks[name] = local_mask
    return predictions, scores, masks


def evaluate_slice(experiment, rules, path, labels):
    predictions, scores, masks = replay_slice(experiment, rules, path)
    correct = predictions == labels
    rows = {}
    for name, rule in rules.items():
        _, shared, temperature, global_temperature, possible = scores[name]
        local_mask = masks[name]
        comparison = compare_matched_selection(predictions, correct, temperature, local_mask,
                                               rule["calibration_temperature_matches"])
        rows[name] = {
            "score_eligible": int(possible.sum()),
            "frozen_shared_sdm": accepted_counts(shared, correct),
            "frozen_global_temperature": accepted_counts(global_temperature, correct),
            "frozen_local_sdm": comparison["test_sdm"],
            "frozen_class_matched_temperature": comparison["test_frozen_temperature"],
            "retrospective_exact_count_temperature": comparison["test_exact_count_temperature"],
        }
    return rows


def prepare_replay(run, data, folders, verified_grid, device):
    experiment = FrozenExperiment("convnext", run, data, device).freeze()
    fit = experiment.describe()
    replayed_artifacts = {Path(path).name: value for path, value in fit["fit_identity"].items()}
    receipts = [json.loads((folder / "experiment_metadata.json").read_text()) for folder in folders]
    for receipt in receipts:
        for key in ("checkpoint_sha256", "metric_source_sha256", "tracks"):
            if receipt[key] != fit[key]:
                raise ValueError(f"Calibration replay differs in {key}")
        saved_artifacts = {Path(path).name: value for path, value in receipt["fit_identity"].items()}
        if saved_artifacts != replayed_artifacts:
            raise ValueError("Calibration artifacts differ from the corruption receipts")

    calibration = read_arrays(run / "calibration_enlarged_outputs.npz")
    standard_ids = read_arrays(run / "split_indices.npz")["standard"]
    rules = freeze_rules(experiment, calibration, standard_ids)
    test_file = data / "cifar100/cifar-100-python/test"
    labels, coarse = official_test_labels(test_file)
    grid = merge_receipts(folders, "convnext", labels, coarse)
    published = json.loads(verified_grid.read_text())
    if grid != published["results"][0] or fingerprint(test_file) != published["test_file_sha256"]:
        raise ValueError("Input exports do not reproduce the published ConvNeXt grid")

    namespace = experiment.ns
    namespace["exact_squared_l2_neighbors"] = cache_exact_neighbors(namespace)
    scope = {(family, severity): folder for receipt, folder in zip(receipts, folders, strict=True)
             for family in receipt["corruptions"] for severity in receipt["severities"]}
    inputs = [("clean", folders[0])]
    inputs.extend((f"{family}_s{severity}", scope[family, severity]) for family in FAMILIES for severity in SEVERITIES)
    identity = {
        "checkpoint_sha256": fit["checkpoint_sha256"],
        "metric_source_sha256": fit["metric_source_sha256"],
        "calibration_artifacts_sha256": replayed_artifacts,
        "verified_grid_sha256": fingerprint(verified_grid),
        "minimum_class_calibration_support": MINIMUM_SUPPORT,
    }
    return PreparedReplay(experiment, calibration, standard_ids, rules, labels, inputs, identity)


def report(run, data, folders, verified_grid, device):
    replay = prepare_replay(run, data, folders, verified_grid, device)
    return {**replay.identity, "rules": replay.rules,
            "conditions": {name: evaluate_slice(replay.experiment, replay.rules,
                                                folder / f"{name}_outputs.npz", replay.labels)
                           for name, folder in replay.inputs}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--convnext", nargs="+", type=Path, required=True)
    parser.add_argument("--verified-grid", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.run, args.data, args.convnext, args.verified_grid, args.device)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
