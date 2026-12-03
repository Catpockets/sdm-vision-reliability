"""Replay frozen CIFAR-100 subset admission policies on aligned corruptions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR100

from evaluate_class_local_sdm import (
    SUPPORT_LEVELS, freeze, local_admitted, matched_temperature_admitted, write_csv,
)
from evaluate_matched_shift import CorruptionSlice, read_arrays
from evaluate_subset_cascade import TRACKS, load_calibration_replay, verify_file
from cifar100_subsets import atomic_json, remap_labels, score_policies, summarize_admissions
from sdm_vision.model import ImageNetResNet
from sdm_vision.train import predict
from shift_metrics import fingerprint

CONDITIONS = (("clean", 0),) + tuple(
    (corruption, severity)
    for corruption in ("gaussian_noise", "motion_blur")
    for severity in (1, 3, 5)
)

PANELS = {
    "original": CONDITIONS,
    "transfer": (("clean", 0),) + tuple(
        (corruption, severity)
        for corruption in ("shot_noise", "impulse_noise", "jpeg_compression")
        for severity in (3, 5)
    ),
}


def frozen_conditions(frozen):
    """Accept only the protocol panels, each with the required clean replay."""
    conditions = tuple(tuple(condition) for condition in frozen["conditions"])
    if conditions not in PANELS.values():
        raise ValueError("Unexpected frozen corruption panel")
    return conditions


class CheckpointPixels:
    """Apply the checkpoint normalization to already-cropped CIFAR inputs."""

    def __init__(self, checkpoint, device):
        self.device = device
        self.mean, self.std = (checkpoint[key].to(device) for key in ("mean", "std"))

    def center_crop(self, batch):
        return batch

    def normalize(self, batch):
        return (batch.float() / 255 - self.mean) / self.std


def load_primary(subsets, receipt, number, draw, settings, device):
    key = f"draw-{number}/checkpoint.pt"
    verify_file(subsets / key, receipt["sha256"][key])
    checkpoint = torch.load(subsets / key, map_location="cpu", weights_only=True)
    if checkpoint["draw"] != draw or checkpoint["settings"] != settings:
        raise ValueError(f"Checkpoint metadata mismatch in draw {number}")
    model = ImageNetResNet(num_classes=len(draw["class_ids"]), stem="cifar")
    model.load_state_dict(checkpoint["model"])
    return model.eval().to(device), CheckpointPixels(checkpoint, device)


def corruption_images(root, corruption, severity, ids, clean_labels):
    source = CorruptionSlice(root, corruption, severity, transform=None)
    if not np.array_equal(source.labels, clean_labels):
        raise ValueError(f"CIFAR-100-C label ordering mismatch for {corruption}/{severity}")
    return source.images[source.offset + ids]


def admission_routes(scores, predictions, track, frozen):
    routes = {
        "resnet_all": np.ones(len(predictions), dtype=bool),
        "sdm_shared": scores[f"{track}_sdm_identity_admitted"],
        "temperature_global": scores[f"{track}_temperature_admitted"],
    }
    for support in SUPPORT_LEVELS:
        sdm = f"sdm_local_min{support}"
        temperature = f"temperature_matched_min{support}"
        routes[sdm] = local_admitted(
            predictions, scores[f"{track}_q_prime"], scores[f"{track}_sdm_identity_confidence"],
            frozen["tracks"][track][sdm],
        )
        routes[temperature] = matched_temperature_admitted(
            predictions, scores[f"{track}_temperature_confidence"],
            frozen["matched_temperature"][track][temperature],
        )
    return routes


def score_draw(subsets, number, draw, plan, receipt, frozen, data, corruption_root, screening, device, conditions):
    key = f"draw-{number}/test_predictions.npz"
    test_hash = verify_file(subsets / key, receipt["sha256"][key])
    if test_hash != screening["source_artifact_sha256"][key]:
        raise ValueError(f"Screened test export mismatch in draw {number}")
    original = read_arrays(subsets / key)
    ids = original["dataset_indices"]
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or len(np.unique(ids)) != len(ids) or np.any((ids < 0) | (ids >= len(data)))):
        raise ValueError(f"Invalid test IDs in draw {number}")
    fine_labels = np.asarray(data.targets)
    labels = remap_labels(fine_labels[ids], draw["class_ids"])
    excluded = np.asarray(next(item["excluded_test_ids"] for item in screening["screening"]
                               if item["draw"] == number), dtype=int)
    seen = np.isin(ids, excluded)
    if (not np.array_equal(fine_labels[ids], original["fine_labels"])
            or not np.array_equal(labels, original["labels"]) or seen.sum() != len(excluded)):
        raise ValueError(f"Test IDs, labels or screening mismatch in draw {number}")

    functions, tracks, _, _ = load_calibration_replay(
        subsets, receipt, number, draw, device, reference_hash=frozen["calibration_artifacts_sha256"]["reference.npz"]
    )
    model, pixels = load_primary(subsets, receipt, number, draw, plan["training"], device)
    rows, individuals = [], {"dataset_indices": ids, "fine_labels": fine_labels[ids], "excluded": seen}
    for corruption, severity in conditions:
        images = (data.data[ids] if not severity else
                  corruption_images(corruption_root, corruption, severity, ids, fine_labels))
        logits, embeddings = predict(model, pixels, np.ascontiguousarray(images.transpose(0, 3, 1, 2)))
        logits = logits.numpy()
        predictions = logits.argmax(1)
        _, scores = score_policies(functions, tracks, {
            "logits": logits, "embeddings": embeddings, "targets": labels,
        }, seen)
        if not severity:
            np.testing.assert_array_equal(predictions, original["predictions"])
            np.testing.assert_allclose(logits, original["logits"], rtol=1e-3, atol=1e-3)
            for name, values in scores.items():
                if name.endswith("_admitted"):
                    np.testing.assert_array_equal(values, original[name], err_msg=name)
        condition = f"{corruption}_{severity}"
        individuals[f"{condition}_predictions"] = np.asarray(draw["class_ids"])[predictions]
        for track in TRACKS:
            for method, admitted in admission_routes(scores, predictions, track, frozen).items():
                individuals[f"{condition}_{track}_{method}_admitted"] = admitted
                rows.append({"draw": number, "corruption": corruption, "severity": severity,
                             "track": track, "method": method,
                             **summarize_admissions(predictions, labels, admitted, seen)})
    return rows, individuals


def run(subsets, routing_path, screening_path, data_root, corruption_root, output, device, conditions=CONDITIONS):
    receipt = json.loads((subsets / "verified-results.json").read_text())
    plan_path = subsets / "plan.json"
    plan_hash = verify_file(plan_path, receipt["sha256"]["plan.json"])
    plan = json.loads(plan_path.read_text())
    routing = json.loads(routing_path.read_text())
    if (plan["mode"] != "benchmark" or len(plan["draws"]) != 5 or plan["draws"] != receipt["draws"]
            or routing.get("primary_plan_sha256") != plan_hash or routing.get("primary_revision") != receipt["candidate"]
            or set(routing.get("calibration_budgets", {})) != {str(number) for number in range(1, 6)}):
        raise ValueError("Expected the five verified draws and their calibration replay")
    frozen = freeze(subsets, plan, receipt, routing, device)
    output.mkdir(parents=True, exist_ok=False)
    frozen_path = output / "frozen-policies.json"
    atomic_json(frozen_path, {"draws": frozen, "subset_plan_sha256": plan_hash,
                              "routing_sha256": fingerprint(routing_path), "conditions": conditions})

    # Freeze every cutoff before opening any clean or corrupted test inputs.
    screening = json.loads(screening_path.read_text())
    if screening["source_plan_sha256"] != plan_hash or screening["training_candidate"] != receipt["candidate"]:
        raise ValueError("Expected the screening receipt for these subset runs")
    inputs = {f"{name}.npy" for name, severity in conditions if severity} | {"labels.npy"}
    corruption_hashes = {name: fingerprint(corruption_root / name) for name in sorted(inputs)}
    data = CIFAR100(data_root, train=False, download=False)
    rows, prediction_hashes = [], {}
    for number, draw in enumerate(plan["draws"], 1):
        if [data.classes[i] for i in draw["class_ids"]] != draw["class_names"]:
            raise ValueError(f"Test class map mismatch in draw {number}")
        draw_rows, individuals = score_draw(
            subsets, number, draw, plan, receipt, frozen[str(number)], data, corruption_root, screening, device, conditions
        )
        rows.extend(draw_rows)
        path = output / f"draw-{number}.npz"
        np.savez_compressed(path, **individuals)
        prediction_hashes[path.name] = fingerprint(path)
        print(f"Verified clean replay and scored {len(conditions) - 1} corruption conditions for draw {number}.", flush=True)
    write_csv(output / "selective.csv", rows)
    atomic_json(output / "results.json", {
        "frozen_policies_sha256": fingerprint(frozen_path),
        "screening_receipt_sha256": fingerprint(screening_path),
        "corruption_sha256": corruption_hashes,
        "predictions_sha256": prediction_hashes,
        "rows": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("subsets", "routing-evidence", "screened-evidence", "data-root", "corruption-root", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--panel", choices=tuple(PANELS), default="original")
    args = parser.parse_args()
    run(args.subsets, args.routing_evidence, args.screened_evidence, args.data_root,
        args.corruption_root, args.output, torch.device(args.device), PANELS[args.panel])


if __name__ == "__main__":
    main()
