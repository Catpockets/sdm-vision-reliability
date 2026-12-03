"""Compare source-center and target-center cutoffs on one frozen PathMNIST model."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from evaluate_class_local_sdm import (
    local_admitted, local_gates, match_by_predicted_class, matched_temperature_admitted, write_csv,
)
from audit_subset_sdm_regions import cutoff_candidates
from cifar100_subsets import (
    TARGET, TRACKS, atomic_json, fit_policies, score_policies, seen_test_pixels, summarize_admissions,
)
from sdm_vision.train import predict, train_resnet
from shift_metrics import fingerprint, metric_functions

DATASET_MD5 = "a8b06965200029087d5bd730944a56c1"
CLASS_COUNT = 9
TRAIN_PER_CLASS = 250
POOL_PER_CLASS = 75
CAL_SEEDS = (110, 111, 112)
STANDARD, ENLARGED = 25, 50
TRAIN_SEED = 42
TRAIN_SPLIT_SEED = 42
EPOCHS = 16
LOCAL_MIN_SUPPORT = 10
MODEL_WIDTHS = {"standard": (64, 128, 256, 512), "compact": (16, 32, 64, 128)}


def balanced_ids(labels, count, seed):
    rng = np.random.default_rng(seed)
    choices = []
    for label in range(CLASS_COUNT):
        candidates = np.flatnonzero(labels == label)
        if len(candidates) < count:
            raise ValueError(f"Class {label} has fewer than {count} examples")
        choices.append(rng.choice(candidates, size=count, replace=False))
    return np.concatenate(choices)


def training_ids(labels, per_class):
    """Use the baseline training patches as the reference for every training budget."""
    if per_class < TRAIN_PER_CLASS:
        raise ValueError(f"Training requires at least {TRAIN_PER_CLASS} examples per class")
    reference = balanced_ids(labels, TRAIN_PER_CLASS, TRAIN_SPLIT_SEED)
    if per_class == TRAIN_PER_CLASS:
        return reference, reference
    unused = np.ones(len(labels), dtype=bool)
    unused[reference] = False
    available = np.flatnonzero(unused)
    additions = available[balanced_ids(labels[available], per_class - TRAIN_PER_CLASS, TRAIN_SPLIT_SEED + 1)]
    return np.concatenate((reference, additions)), reference


def model_pixels(images):
    return np.pad(images.transpose(0, 3, 1, 2), ((0, 0), (0, 0), (4, 4), (4, 4)), mode="reflect")


def infer(model, normalization, images, labels):
    logits, embeddings = predict(model, normalization, model_pixels(images))
    return {"logits": logits.numpy(), "embeddings": embeddings, "targets": labels,
            "predictions": logits.argmax(1).numpy()}


def apply_routes(namespace, reference, pool, evaluation, seed, device, excluded, frozen):
    positions = balanced_ids(pool["targets"], ENLARGED, seed)
    selected = {key: values[positions] for key, values in pool.items()}
    small = np.tile(np.arange(ENLARGED) < STANDARD, CLASS_COUNT)
    tracks = fit_policies(namespace, reference, selected, small, device)
    frozen_rows = {}
    for track in TRACKS:
        mask = small if track == "standard" else np.ones(len(positions), dtype=bool)
        signals = tracks[track]["calibration_signals"]
        classes = selected["predictions"][mask]
        labels = selected["targets"][mask]
        scores = signals["probabilities"][np.arange(len(classes)), classes]
        candidate_rows = list(cutoff_candidates(
            signals["probabilities"], signals["q_prime"], labels, TARGET, namespace["upstream_empirical_quantile"],
        ))
        local = local_gates(candidate_rows, CLASS_COUNT, LOCAL_MIN_SUPPORT)
        admitted = local_admitted(classes, signals["q_prime"], scores, local)
        temperature_scores = namespace["temperature_probabilities"](
            selected["logits"][mask], tracks[track]["temperature"]
        )[np.arange(len(classes)), classes]
        matched = match_by_predicted_class(classes, temperature_scores, admitted, CLASS_COUNT)
        shared = tracks[track]["region"]
        frozen_rows[track] = {"regions": local, "matched_temperature": matched,
                              "temperature": tracks[track]["temperature"],
                              "thresholds": tracks[track]["thresholds"],
                              "shared_sdm": {
                                  "found": bool(shared["found"]),
                                  "q_prime_min": shared["q_prime_min"] if shared["found"] else None,
                                  "thresholds": shared["thresholds"].tolist() if shared["found"] else None,
                              },
                              "class_distance_cdfs": [cdf.tolist() for cdf in tracks[track]["cdfs"]]}
    atomic_json(frozen, {"calibration_pool_positions": positions.tolist(), "tracks": frozen_rows})

    rows, output = score_policies(namespace, tracks, evaluation, excluded)
    predictions = evaluation["predictions"]
    for track, gates in frozen_rows.items():
        sdm = local_admitted(
            predictions, output[f"{track}_q_prime"], output[f"{track}_sdm_identity_confidence"], gates["regions"]
        )
        temperature = output[f"{track}_temperature_confidence"]
        eligible = ~excluded
        retrospective = match_by_predicted_class(
            predictions[eligible], temperature[eligible], sdm[eligible], CLASS_COUNT
        )
        for method, mask in {
            "sdm_local_min10": sdm,
            "temperature_matched_min10": matched_temperature_admitted(
                predictions, temperature, gates["matched_temperature"]
            ),
            "temperature_retrospective_min10": matched_temperature_admitted(
                predictions, temperature, retrospective
            ),
        }.items():
            output[f"{track}_{method}_admitted"] = mask
            rows.append({"track": track, "method": method,
                         **summarize_admissions(predictions, evaluation["targets"], mask, excluded)})
    return rows, output


def load_split(archive, key, size):
    images = archive[f"{key}_images"]
    labels = archive[f"{key}_labels"].reshape(-1)
    if (images.shape != (size, 28, 28, 3) or images.dtype != np.uint8
            or len(labels) != size or not np.array_equal(np.unique(labels), np.arange(CLASS_COUNT))):
        raise ValueError(f"Unexpected PathMNIST {key} data")
    return images, labels


def run(data, output, device, *, train_seed=TRAIN_SEED, train_per_class=TRAIN_PER_CLASS, backbone="standard"):
    with data.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != DATASET_MD5:
            raise ValueError("Expected the official 28px PathMNIST archive")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    with np.load(data, allow_pickle=False) as archive:
        train_images, train_labels = load_split(archive, "train", 89996)
        train_ids, reference_ids = training_ids(train_labels, train_per_class)
        images, labels = train_images[train_ids], train_labels[train_ids]
        del train_images, train_labels
        print(f"Training from scratch on {len(labels)} source patches for {EPOCHS} epochs.", flush=True)
        model, normalization = train_resnet(model_pixels(images), labels, CLASS_COUNT, device,
                                            epochs=EPOCHS, seed=train_seed, batch_size=128,
                                            widths=MODEL_WIDTHS[backbone])
        checkpoint = output / "checkpoint.pt"
        torch.save({"model": model.state_dict(), "mean": normalization.mean.cpu(), "std": normalization.std.cpu()},
                   checkpoint)
        reference_size = len(reference_ids)
        reference = infer(model, normalization, images[:reference_size], labels[:reference_size])
        validation_images, validation_labels = load_split(archive, "val", 10004)
        source_ids = balanced_ids(validation_labels, POOL_PER_CLASS, 104)
        source_images = validation_images[source_ids]
        source = infer(model, normalization, source_images, validation_labels[source_ids])
        target_images, target_labels = load_split(archive, "test", 7180)

    target_ids = balanced_ids(target_labels, POOL_PER_CLASS, 105)
    evaluation_ids = np.setdiff1d(np.arange(len(target_labels)), target_ids)
    target_pool_images = target_images[target_ids]
    evaluation_images = target_images[evaluation_ids]
    excluded = seen_test_pixels(np.concatenate((images, source_images, target_pool_images)), evaluation_images)
    target = infer(model, normalization, target_pool_images, target_labels[target_ids])
    evaluation = infer(model, normalization, evaluation_images, target_labels[evaluation_ids])
    predictions = evaluation["predictions"]
    np.savez_compressed(output / "splits.npz", train=train_ids, reference=reference_ids, source_pool=source_ids,
                        target_pool=target_ids, evaluation=evaluation_ids, excluded=excluded)
    namespace = metric_functions()
    rows, by_class = [], []
    for origin, calibration in (("source", source), ("target", target)):
        for seed in CAL_SEEDS:
            grid, predictions_data = apply_routes(
                namespace, reference, calibration, evaluation, seed, device, excluded,
                output / f"{origin}-{seed}-frozen.json",
            )
            for row in grid:
                context = {"origin": origin, "calibration_seed": seed, "track": row["track"], "method": row["method"]}
                rows.append({**context, **row})
                mask = predictions_data[f"{row['track']}_{row['method']}_admitted"]
                for label in range(CLASS_COUNT):
                    members = predictions == label
                    by_class.append({
                        **context, "predicted_class": label,
                        **summarize_admissions(predictions[members], evaluation["targets"][members],
                                               mask[members], excluded[members]),
                    })
            np.savez_compressed(output / f"{origin}-{seed}.npz",
                                dataset_indices=evaluation_ids, fine_labels=evaluation["targets"],
                                predictions=predictions, excluded=excluded, **predictions_data)
            print(f"Completed {origin} calibration seed {seed}.", flush=True)
    write_csv(output / "selective.csv", rows)
    write_csv(output / "selective_by_predicted_class.csv", by_class)
    atomic_json(output / "results.json", {
        "data_sha256": fingerprint(data), "checkpoint_sha256": fingerprint(checkpoint),
        "splits_sha256": fingerprint(output / "splits.npz"), "device": str(device),
        "train_seed": train_seed, "epochs": EPOCHS, "train_per_class": train_per_class,
        "train_split_seed": TRAIN_SPLIT_SEED, "reference_per_class": TRAIN_PER_CLASS,
        "backbone": backbone, "model_widths": list(MODEL_WIDTHS[backbone]),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "pool_per_class": POOL_PER_CLASS, "calibration_per_class": {"standard": STANDARD, "enlarged": ENLARGED},
        "evaluation": summarize_admissions(predictions, evaluation["targets"], np.ones(len(predictions), dtype=bool), excluded),
        "target_accepted_accuracy": TARGET, "local_minimum_support": LOCAL_MIN_SUPPORT,
        "calibration_seeds": list(CAL_SEEDS), "rows": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--train-seed", type=int, default=TRAIN_SEED, help="Seed for model training")
    parser.add_argument("--train-per-class", type=int, default=TRAIN_PER_CLASS,
                        help=f"Source training patches per class, at least {TRAIN_PER_CLASS}")
    parser.add_argument("--backbone", choices=MODEL_WIDTHS, default="standard")
    args = parser.parse_args()
    run(args.data, args.output, torch.device(args.device),
        train_seed=args.train_seed, train_per_class=args.train_per_class, backbone=args.backbone)


if __name__ == "__main__":
    main()
