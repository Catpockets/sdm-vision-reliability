"""Evaluate frozen CIFAR-100 admission on the exact-overlap-screened CIFAR-10 test set."""

import argparse
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10, CIFAR100

from audit_cifar_class_ood import evaluate_track
from audit_cifar_class_shift import prepare_replay, replay_slice
from evaluate_cifar_fashion_ood import inference_export
from shift_metrics import fingerprint


def overlap_indices(target, source):
    buckets = {}
    for index, image in enumerate(target):
        buckets.setdefault(image.tobytes(), []).append(index)
    return sorted({index for image in source for index in buckets.get(image.tobytes(), ())})


def select_replay(replay, keep):
    predictions, scores, masks = replay
    selected_scores = {track: tuple(values[keep] for values in row) for track, row in scores.items()}
    selected_masks = {track: mask[keep] for track, mask in masks.items()}
    return predictions[keep], selected_scores, selected_masks


def report(run, data, folders, verified_grid, class_shift, export, batch_size, device):
    replay = prepare_replay(run, data, folders, verified_grid, device)
    previous = json.loads(class_shift.read_text())
    if replay.rules != previous["rules"] or any(value != previous[key] for key, value in replay.identity.items()):
        raise ValueError("Replayed calibration differs from the published class-specific report")

    cifar10_root = data / "datasets/cifar10"
    dataset = CIFAR10(cifar10_root, train=False, download=False, transform=replay.experiment.transform)
    if len(dataset) != 10000:
        raise ValueError("Expected the complete CIFAR-10 test set")
    source_root = data / "cifar100"
    development = CIFAR100(source_root, train=True, download=False)
    test = CIFAR100(source_root, train=False, download=False)
    overlap = {
        "cifar100_development": overlap_indices(dataset.data, development.data),
        "cifar100_test": overlap_indices(dataset.data, test.data),
    }
    excluded = sorted(set(overlap["cifar100_development"]) | set(overlap["cifar100_test"]))
    keep = np.ones(len(dataset), dtype=bool)
    keep[excluded] = False
    del development, test
    hashes = {"test_batch": fingerprint(cifar10_root / dataset.base_folder / "test_batch")}
    receipt = inference_export(
        replay, dataset, hashes, export, batch_size, dataset_name="CIFAR-10", label_key="cifar10_labels",
        preprocessing="Use the frozen CIFAR ConvNeXt transform on the original RGB images",
    )

    clean = replay_slice(replay.experiment, replay.rules, folders[0] / "clean_outputs.npz")
    ood = select_replay(replay_slice(replay.experiment, replay.rules, export), keep)
    tracks = {}
    for track, rule in replay.rules.items():
        result = evaluate_track(track, rule, clean, ood, replay.labels, ood_name="cifar10")
        for name, prior in (("class_specific_sdm", "frozen_local_sdm"),
                            ("class_matched_temperature", "frozen_class_matched_temperature")):
            if result["frozen"][name]["clean"] != previous["conditions"]["clean"][track][prior]:
                raise ValueError(f"Original clean admissions changed for {track} {name}")
        tracks[track] = result
    return {
        "inference_receipt": receipt,
        "cifar10_export_sha256": fingerprint(export),
        "verified_grid_sha256": replay.identity["verified_grid_sha256"],
        "class_specific_report_sha256": fingerprint(class_shift),
        "cifar100_source_sha256": {name: fingerprint(source_root / "cifar-100-python" / name)
                                   for name in ("train", "test")},
        "clean_examples": len(replay.labels),
        "official_cifar10_test_examples": len(dataset),
        "excluded_cifar10_indices_by_source": overlap,
        "cifar10_examples": int(keep.sum()),
        "tracks": tracks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--convnext", nargs="+", type=Path, required=True)
    parser.add_argument("--verified-grid", type=Path, required=True)
    parser.add_argument("--class-shift", type=Path, required=True)
    parser.add_argument("--cifar10-export", type=Path, required=True,
                        help="Local NPZ inference export, created if absent.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    evidence = report(args.run, args.data, args.convnext, args.verified_grid, args.class_shift,
                      args.cifar10_export, args.batch_size, args.device)
    with args.output.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
