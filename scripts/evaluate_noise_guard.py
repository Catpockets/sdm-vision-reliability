"""Replay a clean-calibrated noise guard with paired ResNet and ConvNeXt predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR100

from evaluate_class_local_corruption import corruption_images, write_csv
from evaluate_corruption_cascade import load_primary
from evaluate_matched_shift import read_arrays
from evaluate_subset_cascade import indexes_for_ids, summarize, verify_file
from cifar100_subsets import atomic_json
from shift_metrics import fingerprint

QUANTILE = 0.99
GUARD_POLICIES = ("convnext_only", "sdm_local_min1", "temperature_matched_min1")


def pixel_score(images):
    """Mean absolute diagonal difference in 2x2 neighborhoods over RGB."""
    pixels = images.astype(np.int16)
    difference = pixels[:, :-1, :-1] - pixels[:, 1:, :-1] - pixels[:, :-1, 1:] + pixels[:, 1:, 1:]
    return np.abs(difference).mean(axis=(1, 2, 3))


def validation_cutoff(data, split_path, expected_hash):
    verify_file(split_path, expected_hash)
    split = read_arrays(split_path)
    validation = split["validation"]
    used = np.concatenate([split[key] for key in ("train", "validation", "enlarged")])
    if not np.array_equal(np.sort(used), np.arange(len(data))):
        raise ValueError("Expected the complete, disjoint clean development split")
    scores = pixel_score(data.data[validation])
    cutoff = float(np.quantile(scores, QUANTILE, method="higher"))
    return cutoff, len(scores), int(np.count_nonzero(scores > cutoff))


def evaluate_draw(draw, track, method, primary, fallback, labels, base, flagged):
    if base.dtype != bool or base.shape != flagged.shape or flagged.shape != labels.shape:
        raise ValueError(f"Invalid policy mask in draw {draw} for {track}/{method}")
    override = flagged & ~base
    routed = base | flagged
    base_predictions = np.where(base, primary, fallback)
    return {
        **summarize(primary, fallback, labels, routed),
        "base_correct": int((base_predictions == labels).sum()),
        "base_fallback_calls": int((~base).sum()),
        "flagged": int(flagged.sum()),
        "overrides": int(override.sum()),
        "gains_vs_base": int((override & (primary == labels) & (fallback != labels)).sum()),
        "losses_vs_base": int((override & (primary != labels) & (fallback == labels)).sum()),
    }


def run(args):
    routing = json.loads(args.routing_evidence.read_text())
    cascade_path = args.cascade / "cascade.json"
    cascade = json.loads(cascade_path.read_text())
    routing_hash = verify_file(args.routing_evidence, cascade["clean_routing_receipt_sha256"])
    primary_path = args.primary / "results.json"
    verify_file(primary_path, cascade["primary_receipt_sha256"])
    primary = json.loads(primary_path.read_text())

    training = CIFAR100(args.data_root, train=True, download=False)
    split_hash = routing["fallback_artifact_sha256"]["split_indices.npz"]
    cutoff, n, flagged = validation_cutoff(training, args.fallback_splits, split_hash)
    guard = {
        "score": "Mean absolute 2x2 diagonal pixel difference over RGB",
        "clean_validation_quantile": QUANTILE, "score_cutoff": cutoff, "strictly_above": True,
        "validation_examples": n, "validation_flagged": flagged, "validation_split_sha256": split_hash,
    }
    if args.frozen_guard is not None:
        recorded = json.loads(args.frozen_guard.read_text())
        if guard != recorded:
            raise ValueError("Supplied guard does not reproduce on the verified clean validation split")
        guard = recorded
    args.output.mkdir(parents=True, exist_ok=False)
    frozen_path = args.output / "frozen-guard.json"
    atomic_json(frozen_path, guard)

    # The cutoff is frozen before opening either the test images or model outputs.
    for name, digest in primary["corruption_sha256"].items():
        verify_file(args.corruption_root / name, digest)
    logits_path = args.cascade / "fallback-logits.npz"
    verify_file(logits_path, cascade["fallback_logits_sha256"])
    logits = read_arrays(logits_path)
    test = CIFAR100(args.data_root, train=False, download=False)
    targets = np.asarray(test.targets)
    draws, conditions = load_primary(args.primary, primary, routing, targets)
    union = logits["dataset_indices"]
    expected = np.unique(np.concatenate([ids for _, _, ids, _ in draws]))
    if (len(union) != len(expected) or not np.array_equal(union, expected)
            or not np.array_equal(logits["fine_labels"], targets[union])):
        raise ValueError("Fallback export does not cover the expected eligible test IDs")

    all_rows = []
    scores_by_condition = {"dataset_indices": union}
    existing = {(r["draw"], r["corruption"], r["severity"], r["track"], r["method"]): r for r in cascade["rows"]}
    for corruption, severity in conditions:
        prefix = f"{corruption}_{severity}"
        images = (corruption_images(args.corruption_root, corruption, severity, union, targets)
                  if severity else test.data[union])
        scores = pixel_score(images)
        scores_by_condition[f"{prefix}_scores"] = scores
        for number, classes, ids, arrays in draws:
            positions = indexes_for_ids(union, ids)
            flags = scores[positions] > cutoff
            fallback = classes[logits[f"{prefix}_logits"][np.ix_(positions, classes)].argmax(axis=1)]
            labels = arrays["fine_labels"]
            predictions = arrays[f"{prefix}_predictions"]
            for method in GUARD_POLICIES:
                track = "all" if method == "convnext_only" else "enlarged"
                base = (np.zeros(len(labels), dtype=bool) if track == "all" else
                        arrays[f"{prefix}_{track}_{method}_admitted"])
                row = evaluate_draw(number, track, method, predictions, fallback, labels, base, flags)
                old = existing[number, corruption, severity, track, method]
                if (row["base_correct"], row["base_fallback_calls"]) != (old["correct"], old["fallback_calls"]):
                    raise ValueError(f"Baseline replay mismatch in draw {number} for {prefix}/{method}")
                all_rows.append({
                    "draw": number, "corruption": corruption, "severity": severity,
                    "track": track, "base_method": method, **row,
                })
    scores_path = args.output / "scores.npz"
    np.savez_compressed(scores_path, **scores_by_condition)
    write_csv(args.output / "guard.csv", all_rows)
    atomic_json(args.output / "guard.json", {
        "frozen_guard_sha256": fingerprint(frozen_path),
        "clean_routing_receipt_sha256": routing_hash,
        "cascade_receipt_sha256": fingerprint(cascade_path),
        "scores_sha256": fingerprint(scores_path),
        "rows": all_rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "cascade", "routing-evidence", "fallback-splits", "data-root", "corruption-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--frozen-guard", type=Path, help="Require an exact replay of this clean guard receipt")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
