"""Evaluate frozen CIFAR-100 ConvNeXt admission on Fashion-MNIST far-OOD."""

import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from torch.utils.data import DataLoader
from torchvision.datasets import FashionMNIST
from torchvision.datasets.utils import check_integrity

from audit_cifar_class_ood import evaluate_track
from audit_cifar_class_shift import prepare_replay, replay_slice
from evaluate_matched_shift import infer
from shift_metrics import fingerprint

TEST_EXAMPLES = 10000
DATASET_KEY = "fashion_mnist"


def official_fashion(data, transform):
    dataset = FashionMNIST(data / "datasets/fashion_mnist", train=False, download=False,
                           transform=lambda image: transform(image.convert("RGB")))
    raw = Path(dataset.raw_folder)
    test_files = {name: digest for name, digest in dataset.resources if name.startswith("t10k-")}
    hashes = {}
    for name, digest in test_files.items():
        compressed = raw / name
        extracted = raw / name.removesuffix(".gz")
        if not check_integrity(compressed, digest) or gzip.decompress(compressed.read_bytes()) != extracted.read_bytes():
            raise ValueError(f"Fashion-MNIST archive and extracted test file differ: {name}")
        hashes[extracted.name] = fingerprint(extracted)
    if len(dataset) != TEST_EXAMPLES:
        raise ValueError("Expected all 10,000 Fashion-MNIST test images")
    return dataset, hashes


def policy_outputs(experiment, arrays):
    scores = {}
    for (track, method), (probabilities, predictions, admitted, _) in experiment.methods(arrays).items():
        key = f"{track}__{method}"
        scores[f"{key}__confidence"] = probabilities[np.arange(len(predictions)), predictions]
        scores[f"{key}__prediction"] = predictions
        scores[f"{key}__admitted"] = admitted
    return scores


def inference_export(replay, dataset, hashes, path, batch_size, *, dataset_name, label_key, preprocessing):
    experiment = replay.experiment
    receipt = {
        "checkpoint_sha256": replay.identity["checkpoint_sha256"],
        "calibration_artifacts_sha256": replay.identity["calibration_artifacts_sha256"],
        "test_files_sha256": hashes,
        "preprocessing": preprocessing,
        "inference_driver_sha256": fingerprint(Path(__file__).with_name("evaluate_matched_shift.py")),
        "device": str(experiment.device),
        "batch_size": batch_size,
    }
    if not path.exists():
        print(f"Running the frozen checkpoint on {len(dataset):,} {dataset_name} images", flush=True)
        arrays = infer(experiment.model, DataLoader(dataset, batch_size=batch_size), experiment.device, "convnext")
        if not np.array_equal(arrays["targets"], np.asarray(dataset.targets)):
            raise ValueError(f"{dataset_name} inference changed the official test order")
        scores = policy_outputs(experiment, arrays)
        with NamedTemporaryFile(dir=path.parent) as stream:
            np.savez_compressed(stream, logits=arrays["logits"], embeddings=arrays["embeddings"],
                                **{label_key: arrays["targets"]}, dataset_indices=np.arange(len(dataset)),
                                receipt=json.dumps(receipt, sort_keys=True), **scores)
            stream.flush()
            os.link(stream.name, path)
        print("Saved the complete inference export", flush=True)
        return receipt
    with np.load(path, allow_pickle=False) as arrays:
        values = {key: arrays[key] for key in ("logits", "embeddings")}
        if (json.loads(arrays["receipt"].item()) != receipt
                or values["logits"].shape != (len(dataset), 100)
                or values["embeddings"].shape != (len(dataset), 768)
                or any(not np.isfinite(value).all() for value in values.values())
                or not np.array_equal(arrays["dataset_indices"], np.arange(len(dataset)))
                or not np.array_equal(arrays[label_key], np.asarray(dataset.targets))):
            raise ValueError(f"{dataset_name} export does not match the checkpoint or official test order")
        for name, score in policy_outputs(experiment, values).items():
            if not np.array_equal(score, arrays[name]):
                raise ValueError(f"{dataset_name} export has inconsistent scores in {name}")
    return receipt


def report(run, data, folders, verified_grid, class_shift, export, batch_size, device):
    replay = prepare_replay(run, data, folders, verified_grid, device)
    previous = json.loads(class_shift.read_text())
    if replay.rules != previous["rules"] or any(value != previous[key] for key, value in replay.identity.items()):
        raise ValueError("Replayed calibration differs from the published class-specific report")
    dataset, hashes = official_fashion(data, replay.experiment.transform)
    receipt = inference_export(
        replay, dataset, hashes, export, batch_size, dataset_name="Fashion-MNIST", label_key="fashion_labels",
        preprocessing="Convert grayscale to RGB, then use the frozen CIFAR ConvNeXt transform",
    )
    clean = replay_slice(replay.experiment, replay.rules, folders[0] / "clean_outputs.npz")
    ood = replay_slice(replay.experiment, replay.rules, export)
    tracks = {}
    for track, rule in replay.rules.items():
        result = evaluate_track(track, rule, clean, ood, replay.labels, ood_name=DATASET_KEY)
        for new, prior in (("class_specific_sdm", "frozen_local_sdm"),
                           ("class_matched_temperature", "frozen_class_matched_temperature")):
            if result["frozen"][new]["clean"] != previous["conditions"]["clean"][track][prior]:
                raise ValueError(f"Original clean admissions changed for {track} {new}")
        tracks[track] = result
    return {
        "inference_receipt": receipt,
        "fashion_export_sha256": fingerprint(export),
        "verified_grid_sha256": replay.identity["verified_grid_sha256"],
        "class_specific_report_sha256": fingerprint(class_shift),
        "clean_examples": len(replay.labels),
        "fashion_mnist_examples": len(dataset),
        "tracks": tracks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--convnext", nargs="+", type=Path, required=True)
    parser.add_argument("--verified-grid", type=Path, required=True)
    parser.add_argument("--class-shift", type=Path, required=True)
    parser.add_argument("--fashion-export", type=Path, required=True,
                        help="Local NPZ inference export, created if absent.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    evidence = report(args.run, args.data, args.convnext, args.verified_grid, args.class_shift,
                      args.fashion_export, args.batch_size, args.device)
    with args.output.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
