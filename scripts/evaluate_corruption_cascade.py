"""Measure full-coverage cascade accuracy from frozen CIFAR-100-C admissions."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.datasets import CIFAR100
from torchvision.models import convnext_tiny

from evaluate_class_local_corruption import CONDITIONS, SUPPORT_LEVELS, corruption_images, write_csv
from evaluate_matched_shift import convnext_transform, read_arrays
from evaluate_subset_cascade import TRACKS, indexes_for_ids, summarize, verify_file
from cifar100_subsets import atomic_json
from shift_metrics import fingerprint


@torch.inference_mode()
def fallback_logits(model, images, transform, device, batch_size):
    logits = []
    for start in range(0, len(images), batch_size):
        batch = torch.stack([transform(Image.fromarray(image)) for image in images[start:start + batch_size]])
        logits.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(logits)


def load_primary(primary, result, routing, test_labels):
    frozen_path = primary / "frozen-policies.json"
    verify_file(frozen_path, result["frozen_policies_sha256"])
    frozen = json.loads(frozen_path.read_text())
    if (frozen["subset_plan_sha256"] != routing["primary_plan_sha256"]
            or frozen["conditions"] != [list(condition) for condition in CONDITIONS]
            or len(routing["draws"]) != 5):
        raise ValueError("Primary scores do not match the five clean cascade draws")
    draws = []
    for draw in routing["draws"]:
        number = draw["draw"]
        classes = np.asarray(draw["class_ids"])
        path = primary / f"draw-{number}.npz"
        verify_file(path, result["predictions_sha256"][path.name])
        arrays = read_arrays(path)
        ids = arrays["dataset_indices"]
        expected = np.flatnonzero(np.isin(test_labels, classes))
        order = indexes_for_ids(ids, expected)
        if len(ids) != len(expected) or not np.array_equal(arrays["fine_labels"][order], test_labels[expected]):
            raise ValueError(f"Primary IDs or labels mismatch in draw {number}")
        keep = ~np.isin(ids, draw["excluded_exact_pixel_ids"])
        if np.any(arrays["excluded"] & keep) or (~keep).sum() != len(draw["excluded_exact_pixel_ids"]):
            raise ValueError(f"Cascade exclusions do not cover the primary exclusions in draw {number}")
        draws.append((number, classes, ids[keep], {name: values[keep] for name, values in arrays.items()}))
    return draws


def join_draw(number, classes, arrays, condition, fallback):
    prefix = f"{condition[0]}_{condition[1]}"
    primary = arrays[f"{prefix}_predictions"]
    labels = arrays["fine_labels"]
    if not np.isin(primary, classes).all() or not np.isin(labels, classes).all():
        raise ValueError(f"Out-of-draw prediction or label in draw {number}")
    rows = []
    masks = {
        ("all", "convnext_only"): np.zeros(len(labels), dtype=bool),
        ("all", "resnet_only"): np.ones(len(labels), dtype=bool),
    }
    for track in TRACKS:
        methods = ("sdm_shared", "temperature_global") + tuple(
            method for support in SUPPORT_LEVELS
            for method in (f"sdm_local_min{support}", f"temperature_matched_min{support}")
        )
        for method in methods:
            masks[track, method] = arrays[f"{prefix}_{track}_{method}_admitted"]
    for (track, method), mask in masks.items():
        if mask.shape != labels.shape or mask.dtype != bool:
            raise ValueError(f"Invalid admission mask in draw {number} for {track}/{method}")
        rows.append({
            "draw": number, "corruption": condition[0], "severity": condition[1], "track": track, "method": method,
            **summarize(primary, fallback, labels, mask),
        })
    return rows


def run(args):
    device = torch.device(args.device)
    routing = json.loads(args.routing_evidence.read_text())
    primary_receipt = args.primary / "results.json"
    result = json.loads(primary_receipt.read_text())
    for name, digest in result["corruption_sha256"].items():
        verify_file(args.corruption_root / name, digest)
    verify_file(args.checkpoint, routing["fallback_checkpoint_sha256"])
    verify_file(args.clean_fallback, routing["fallback_artifact_sha256"]["test_outputs.npz"])

    test = CIFAR100(args.data_root, train=False, download=False)
    labels = np.asarray(test.targets)
    draws = load_primary(args.primary, result, routing, labels)
    union = np.unique(np.concatenate([ids for _, _, ids, _ in draws]))
    clean = read_arrays(args.clean_fallback)
    order = indexes_for_ids(clean["dataset_indices"], union)
    reference = clean["logits"][order]
    if reference.shape != (len(union), len(test.classes)) or not np.array_equal(clean["targets"][order], labels[union]):
        raise ValueError("Clean ConvNeXt export does not match official CIFAR-100")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = convnext_tiny(weights=None, num_classes=len(test.classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model.eval().to(device)
    transform = convnext_transform()

    args.output.mkdir(parents=True, exist_ok=False)
    rows, logits_by_condition = [], {"dataset_indices": union, "fine_labels": labels[union]}
    for condition in CONDITIONS:
        corruption, severity = condition
        images = (corruption_images(args.corruption_root, corruption, severity, union, labels)
                  if severity else test.data[union])
        logits = fallback_logits(model, images, transform, device, args.batch_size)
        if not np.isfinite(logits).all():
            raise ValueError(f"Non-finite fallback logits for {condition}")
        logits_by_condition[f"{corruption}_{severity}_logits"] = logits
        if not severity:
            np.testing.assert_allclose(logits, reference, rtol=1e-3, atol=1e-3)

        for number, classes, ids, arrays in draws:
            positions = indexes_for_ids(union, ids)
            fallback = classes[logits[np.ix_(positions, classes)].argmax(axis=1)]
            if not severity:
                expected = classes[reference[np.ix_(positions, classes)].argmax(axis=1)]
                np.testing.assert_array_equal(fallback, expected)
            rows.extend(join_draw(number, classes, arrays, condition, fallback))
        print(f"Scored ConvNeXt on {len(union)} unique eligible images for {corruption}/{severity}.", flush=True)

    export = args.output / "fallback-logits.npz"
    np.savez_compressed(export, **logits_by_condition)
    write_csv(args.output / "cascade.csv", rows)
    atomic_json(args.output / "cascade.json", {
        "primary_receipt_sha256": fingerprint(primary_receipt),
        "clean_routing_receipt_sha256": fingerprint(args.routing_evidence),
        "convnext_checkpoint_sha256": routing["fallback_checkpoint_sha256"],
        "fallback_logits_sha256": fingerprint(export),
        "rows": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary", "routing-evidence", "checkpoint", "clean-fallback", "data-root", "corruption-root", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    run(args)


if __name__ == "__main__":
    main()
