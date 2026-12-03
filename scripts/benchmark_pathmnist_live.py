"""Time real PathMNIST inference with one request in flight and no batch wait."""

import argparse
import csv
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch

from evaluate_pathmnist_recalibration import CLASS_COUNT, MODEL_WIDTHS, infer, model_pixels
from evaluate_subset_cascade import indexes_for_ids, verify_file
from sdm_vision.model import ImageNetResNet
from shift_metrics import fingerprint, metric_functions

MODES = ("compact_only", "standard_only", "sdm", "temperature")
SEED = 42
ORIGIN, CALIBRATION_SEED, TRACK = "target", 110, "enlarged"
SAMPLE_SEED = 2601


def restore_model(folder, backbone, device):
    report = json.loads((folder / "results.json").read_text())
    checkpoint = folder / "checkpoint.pt"
    verify_file(checkpoint, report["checkpoint_sha256"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ImageNetResNet(num_classes=CLASS_COUNT, stem="cifar", widths=MODEL_WIDTHS[backbone])
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    return model, saved["mean"].to(device), saved["std"].to(device)


class Predictor:
    def __init__(self, model, mean, std, device):
        self.model, self.mean, self.std, self.device = model, mean, std, device

    @staticmethod
    def center_crop(batch):
        return batch[..., 2:-2, 2:-2]

    def normalize(self, pixels):
        return (pixels.float() / 255 - self.mean) / self.std

    def features(self, pixels):
        return self.model.embed(self.normalize(pixels.to(self.device)))

    def classify(self, pixels):
        return int(self.model.classifier(self.features(pixels)).argmax(1).item())


class LiveCascade:
    def __init__(self, compact, standard, policy, reference, namespace):
        self.compact, self.standard = compact, standard
        self.policy, self.reference, self.namespace = policy, reference, namespace
        embeddings = torch.as_tensor(reference["embeddings"], dtype=torch.float32)
        self.center = embeddings.mean()
        self.scale = embeddings.std().clamp_min(torch.finfo(embeddings.dtype).eps)
        self.center = self.center.to(compact.device)
        self.scale = self.scale.to(compact.device)
        self.support = (embeddings.to(compact.device) - self.center) / self.scale
        self.support_norm = self.support.square().sum(1)
        self.neighbors = min(len(embeddings), int(np.bincount(reference["targets"]).max()) + 1)
        self.cdfs = [np.asarray(cdf, dtype=np.float32) for cdf in policy["class_distance_cdfs"]]
        namespace["reference"] = reference

    def sdm_signals(self, logits, features, labels):
        query = (features - self.center) / self.scale
        squared = (query.square().sum(1, keepdim=True)
                   + self.support_norm.unsqueeze(0) - 2 * query @ self.support.T).clamp_min_(0)
        distances, indices = torch.topk(squared, k=self.neighbors, dim=1, largest=False, sorted=True)
        q = self.namespace["consecutive_correct_match_count"](indices.cpu().numpy(), labels)
        d = self.namespace["conservative_distance_quantile"](distances[:, 0].cpu().numpy(), self.cdfs)
        confidence = self.namespace["sdm_activation"](logits, q, d)[np.arange(len(labels)), labels]
        return self.namespace["rescaled_similarity"](q, confidence), confidence

    def sdm_admits(self, logits, features, label):
        gate = self.policy["regions"][label]
        if gate is None:
            return False
        similarity, confidence = self.sdm_signals(logits, features, np.array([label]))
        return bool(similarity[0] >= gate["q_prime_min"] and confidence[0] >= gate["score_min"])

    @torch.inference_mode()
    def serve(self, image, mode):
        pixels = self.compact.center_crop(torch.from_numpy(model_pixels(image[None, ...])))
        if mode == "compact_only":
            return self.compact.classify(pixels), False
        if mode == "standard_only":
            return self.standard.classify(pixels), True
        features = self.compact.features(pixels)
        logits = self.compact.model.classifier(features).cpu().numpy()
        label = int(logits.argmax(1)[0])
        if mode == "sdm":
            accepted = self.sdm_admits(logits, features, label)
        elif mode == "temperature":
            gate = self.policy["matched_temperature"][label]["threshold"]
            accepted = (gate is not None and
                        self.namespace["temperature_probabilities"](logits, self.policy["temperature"])[0, label] >= gate)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return (label, False) if accepted else (self.standard.classify(pixels), True)


    @torch.inference_mode()
    def serve_batch(self, images, mode):
        if len(images) == 1:
            label, fallback = self.serve(images[0], mode)
            return np.array([label]), np.array([fallback])
        pixels = self.compact.center_crop(torch.from_numpy(model_pixels(images)))
        if mode == "standard_only":
            labels = self.standard.model.classifier(self.standard.features(pixels)).argmax(1).cpu().numpy()
            return labels, np.ones(len(images), dtype=bool)
        features = self.compact.features(pixels)
        logits = self.compact.model.classifier(features).cpu().numpy()
        labels = logits.argmax(1)
        if mode == "compact_only":
            return labels, np.zeros(len(images), dtype=bool)
        if mode == "sdm":
            gates = [self.policy["regions"][label] for label in labels]
            eligible = np.array([gate is not None for gate in gates])
            accepted = np.zeros(len(labels), dtype=bool)
            if eligible.any():
                similarity, confidence = self.sdm_signals(logits[eligible], features[eligible], labels[eligible])
                selected = [gate for gate in gates if gate is not None]
                accepted[eligible] = ((similarity >= [gate["q_prime_min"] for gate in selected])
                                      & (confidence >= [gate["score_min"] for gate in selected]))
        elif mode == "temperature":
            gates = self.policy["matched_temperature"]
            cutoffs = np.array([gates[label]["threshold"] if gates[label]["threshold"] is not None
                                else np.inf for label in labels])
            confidence = self.namespace["temperature_probabilities"](logits, self.policy["temperature"])
            accepted = confidence[np.arange(len(labels)), labels] >= cutoffs
        else:
            raise ValueError(f"Unknown mode: {mode}")
        fallback = ~accepted
        if fallback.any():
            labels[fallback] = self.standard.model.classifier(
                self.standard.features(pixels[fallback])
            ).argmax(1).cpu().numpy()
        return labels, fallback


def expected_routes(primary, secondary, indices):
    first = indexes_for_ids(primary["dataset_indices"], indices)
    second = indexes_for_ids(secondary["dataset_indices"], indices)
    compact, standard = primary["predictions"][first], secondary["predictions"][second]
    if not np.array_equal(primary["fine_labels"][first], secondary["fine_labels"][second]):
        raise ValueError("Saved labels differ between models")
    return {
        "compact_only": (compact, np.zeros(len(indices), dtype=bool)),
        "standard_only": (standard, np.ones(len(indices), dtype=bool)),
        **{mode: (np.where(accepted, compact, standard), ~accepted)
           for mode, accepted in (
               ("sdm", primary[f"{TRACK}_sdm_local_min10_admitted"][first]),
               ("temperature", primary[f"{TRACK}_temperature_matched_min10_admitted"][first]),
           )},
    }


def measure(serve, images, indices, expected, repeats):
    rows = []
    for repeat in range(repeats):
        for position, (index, image) in enumerate(zip(indices, images, strict=True)):
            offset = (position + repeat) % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                start = perf_counter_ns()
                prediction, fallback = serve(image, mode)
                elapsed = perf_counter_ns() - start
                labels, falls = expected[mode]
                if prediction != labels[position] or fallback != falls[position]:
                    raise ValueError(f"Live parity failed for {mode} at held-out patch {index}: "
                                     f"got {(prediction, fallback)}, expected {(labels[position], falls[position])}")
                rows.append({"repeat": repeat + 1, "dataset_index": int(index), "mode": mode,
                             "prediction": prediction, "standard_called": fallback, "latency_ns": elapsed})
    return rows


def prepare(data, runs, device, count):
    if count < 1:
        raise ValueError("Expected a positive sample size")
    torch.set_num_threads(2)
    compact_root, standard_root = runs / f"compact-b750-s{SEED}", runs / f"b750-s{SEED}"
    compact_report = json.loads((compact_root / "results.json").read_text())
    standard_report = json.loads((standard_root / "results.json").read_text())
    if compact_report["data_sha256"] != standard_report["data_sha256"]:
        raise ValueError("Model receipts refer to different datasets")
    verify_file(data, compact_report["data_sha256"])
    verify_file(compact_root / "splits.npz", compact_report["splits_sha256"])
    compact = Predictor(*restore_model(compact_root, "compact", device), device)
    standard = Predictor(*restore_model(standard_root, "standard", device), device)
    frozen = compact_root / f"{ORIGIN}-{CALIBRATION_SEED}-frozen.json"
    primary = compact_root / f"{ORIGIN}-{CALIBRATION_SEED}.npz"
    secondary = standard_root / "source-110.npz"
    policy = json.loads(frozen.read_text())["tracks"][TRACK]

    with np.load(compact_root / "splits.npz", allow_pickle=False) as split:
        ref_ids = split["reference"]
        eligible = split["evaluation"][~split["excluded"]]
    if count > len(eligible):
        raise ValueError("Requested more patches than the eligible cohort")
    rng = np.random.default_rng(SAMPLE_SEED)
    indices = rng.choice(eligible, size=count, replace=False)
    with np.load(data, allow_pickle=False) as archive:
        reference_images = archive["train_images"][ref_ids]
        reference_labels = archive["train_labels"].ravel()[ref_ids]
        images = archive["test_images"][indices]
    reference = infer(compact.model, compact, reference_images, reference_labels)
    cascade = LiveCascade(compact, standard, policy, reference, metric_functions())
    with np.load(primary, allow_pickle=False) as first, np.load(secondary, allow_pickle=False) as second:
        expected = expected_routes(first, second, indices)
    receipt = {
        "device": str(device), "torch": str(torch.__version__), "platform": platform.platform(),
        "model_seed": SEED, "calibration_origin": ORIGIN, "calibration_seed": CALIBRATION_SEED,
        "calibration_track": TRACK, "cpu_threads": torch.get_num_threads(), "warmup_per_mode": min(count, 32),
        "compact_checkpoint_sha256": compact_report["checkpoint_sha256"],
        "standard_checkpoint_sha256": standard_report["checkpoint_sha256"],
        "frozen_policy_sha256": fingerprint(frozen), "primary_decisions_sha256": fingerprint(primary),
        "standard_decisions_sha256": fingerprint(secondary), "data_sha256": compact_report["data_sha256"],
        "sample_seed": SAMPLE_SEED, "n_patches": count,
    }
    return cascade, images, indices, expected, receipt


def run(data, runs, output, device, count, repeats):
    if repeats < 1:
        raise ValueError("Expected a positive repeat count")
    cascade, images, indices, expected, receipt = prepare(data, runs, device, count)
    for image in images[:32]:
        for mode in MODES:
            cascade.serve(image, mode)
    rows = measure(cascade.serve, images, indices, expected, repeats)
    result = {}
    for mode in MODES:
        subset = [row for row in rows if row["mode"] == mode]
        timing = np.array([row["latency_ns"] for row in subset]) / 1e6
        result[mode] = {"n": len(timing), "standard_calls": sum(row["standard_called"] for row in subset),
                        "mean_ms": float(timing.mean()), "p50_ms": float(np.median(timing)),
                        "p95_ms": float(np.quantile(timing, .95))}
    receipt.update(repeats=repeats, modes=result)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result_text = json.dumps(receipt, indent=2)
    (output / "summary.json").write_text(result_text + "\n")
    print(result_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--patches", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run(args.data, args.runs, args.output, torch.device(args.device), args.patches, args.repeats)


if __name__ == "__main__":
    main()
