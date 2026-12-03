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


def infer_with_threads(model, loader, device, backbone, threads=None):
    previous = torch.get_num_threads()
    if threads is None or threads == previous:
        return infer(model, loader, device, backbone)
    torch.set_num_threads(threads)
    try:
        return infer(model, loader, device, backbone)
    finally:
        torch.set_num_threads(previous)


def verify_inference_threads(experiment, data, sample, device, backbone, batch_size, threads):
    family, severity, _ = sample
    dataset = CorruptionSlice(data / "CIFAR-100-C", family, severity, experiment.transform)
    loader = DataLoader(Subset(dataset, np.arange(min(batch_size, len(dataset)))), batch_size=batch_size)
    ordinary = infer_with_threads(experiment.model, loader, device, backbone)
    limited = infer_with_threads(experiment.model, loader, device, backbone, threads)
    if ordinary.keys() != limited.keys() or any(not np.array_equal(ordinary[key], limited[key]) for key in ordinary):
        raise ValueError("Inference outputs changed with the requested thread count")
    print(f"Verified identical inference outputs with {torch.get_num_threads()} and {threads} host threads", flush=True)


def cache_exact_neighbors(namespace):
    original = namespace["exact_squared_l2_neighbors"]
    reference = namespace["reference_embeddings"]
    device = namespace["DEVICE"]
    support = torch.as_tensor(reference, dtype=torch.float32, device=device)
    squared_norm = support.square().sum(1)

    @torch.inference_mode()
    def cached(reference_values, query_values, *, neighbors, batch_size=192):
        if reference_values is not reference:
            return original(reference_values, query_values, neighbors=neighbors, batch_size=batch_size)
        distances, indices = [], []
        for start in range(0, len(query_values), batch_size):
            query = torch.as_tensor(query_values[start:start + batch_size], dtype=torch.float32, device=device)
            squared = (query.square().sum(1, keepdim=True)
                       + squared_norm.unsqueeze(0) - 2 * query @ support.T).clamp_min_(0)
            near, ids = torch.topk(squared, k=min(neighbors, len(support)), dim=1, largest=False, sorted=True)
            distances.append(near.cpu())
            indices.append(ids.cpu())
        return torch.cat(distances).numpy(), torch.cat(indices).numpy()

    return cached


def verify_and_cache_neighbors(experiment, output, first_condition):
    with np.load(output / f"{first_condition}_outputs.npz", allow_pickle=False) as archive:
        sample = {key: archive[key][:512] for key in ("logits", "embeddings")}
    original = experiment.methods(sample)
    experiment.ns["exact_squared_l2_neighbors"] = cache_exact_neighbors(experiment.ns)
    cached = experiment.methods(sample)
    if original.keys() != cached.keys() or any(
        not np.array_equal(left, right)
        for key in original for left, right in zip(original[key], cached[key], strict=True)
    ):
        raise ValueError("Cached neighbor search changed probabilities or decisions")
    print("Verified exact policy parity for cached neighbor search on 512 saved patches", flush=True)


def continue_run(backbone, run, data, output, device, batch_size, inference_threads=None, cache_neighbors=False):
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

    if inference_threads is not None:
        verify_inference_threads(experiment, data, grid[0], device, backbone, batch_size, inference_threads)
    if cache_neighbors:
        verify_and_cache_neighbors(experiment, output, grid[0][2])

    for family, severity, condition in grid:
        if valid_saved_slice(output, condition, policies, records, fine, coarse):
            print(f"Verified saved {condition}", flush=True)
            continue
        dataset = CorruptionSlice(data / "CIFAR-100-C", family, severity, experiment.transform)
        indices = np.arange(len(dataset))
        loader = DataLoader(Subset(dataset, indices), batch_size=batch_size)
        arrays = infer_with_threads(experiment.model, loader, device, backbone, inference_threads)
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
    parser.add_argument("--inference-threads", type=int,
                        help="Limit host threads during inference after checking exact output parity")
    parser.add_argument("--cache-exact-neighbors", action="store_true",
                        help="Reuse ConvNeXt SDM reference tensors after verifying policy parity")
    args = parser.parse_args()
    if args.cache_exact_neighbors and args.backbone != "convnext":
        parser.error("Cached exact neighbors apply to the ConvNeXt identity adaptor")
    if args.inference_threads is not None and args.inference_threads < 1:
        parser.error("Inference threads must be positive")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    lock = args.output_dir / ".corruption-resume.lock"
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A recovery worker already holds this benchmark lock") from error
        continue_run(args.backbone, args.run_dir, args.data_root, args.output_dir,
                     torch.device(args.device), args.batch_size, args.inference_threads, args.cache_exact_neighbors)



if __name__ == "__main__":
    main()
