"""Audit a full ConvNeXt notebook run or the original one-epoch CIFAR-10 and SVHN pair."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from audit_cifar_corruption_slices import grouped_aurc
from audit_cifar_far_ood import auc
from audit_subset_sdm_regions import cutoff_candidates
from benchmark_datasets import DATASETS, load_dataset
from build_dataset_notebooks import CATALOG, ROOT
from evaluate_class_local_sdm import local_admitted, local_gates, match_by_predicted_class, matched_temperature_admitted
from shift_metrics import admission_mask, fingerprint, metric_functions, notebook_definitions, threshold_for_target

COUNTS = {"cifar10": (50000, 10000), "svhn": (73257, 26032), "mnist": (60000, 10000),
          "fashion_mnist": (60000, 10000), "kmnist": (60000, 10000), "emnist_balanced": (112800, 18800)}
TRACKS = ("standard_25", "enlarged_100")
NOTEBOOKS = {key: ROOT / "notebooks" / f"{number}_{key}_sdm_calibration_comparison.ipynb"
             for number, key, *_ in CATALOG if key in COUNTS}


def verify_splits(splits, labels, classes=10):
    for key in ("train", "validation", "standard", "enlarged"):
        ids = splits[key]
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Invalid IDs in the {key} split")
    partition = np.concatenate([splits[key] for key in ("train", "validation", "enlarged")])
    if not np.array_equal(np.sort(partition), np.arange(len(labels))) or not np.isin(splits["standard"], splits["enlarged"]).all():
        raise ValueError("Expected a complete train partition with nested calibration")
    for key, budget in (("validation", 25), ("standard", 25), ("enlarged", 100)):
        if not np.array_equal(np.bincount(labels[splits[key]], minlength=classes), np.full(classes, budget)):
            raise ValueError(f"Unexpected per-class label budget in {key}")


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, field, expected):
    result = {row[field]: row for row in rows}
    if len(result) != len(rows) or result.keys() != set(expected):
        raise ValueError(f"Unexpected rows indexed by {field}")
    return result


def verify_close(actual, expected, field):
    if not np.allclose(actual, expected, rtol=1e-6, atol=1e-8):
        raise ValueError(f"Audited value disagrees with source at {field}")


def accepted_counts(mask, correct):
    return {"admitted": int(mask.sum()), "correct_admitted": int((mask & correct).sum())}


def checkpoint_policy(archive, ids, targets, key, *, classes=10, embeddings=False):
    if (not np.array_equal(archive["dataset_indices"], ids)
            or not np.array_equal(archive["targets"], targets)
            or archive["logits"].shape != (len(ids), classes)
            or not np.isfinite(archive["logits"]).all()
            or not np.array_equal(archive["predictions"], archive["logits"].argmax(axis=1))):
        raise ValueError(f"Expected aligned logits and predictions for {key}")
    if embeddings and archive["embeddings"].shape != (len(ids), 768):
        raise ValueError(f"Missing or incomplete embeddings for {key}")


def make_baseline(calibration, test, temperature, namespace):
    probabilities = namespace["temperature_probabilities"]
    score = probabilities(calibration["logits"], temperature).max(1)
    correct = calibration["predictions"] == calibration["targets"]
    cutoff = threshold_for_target(score, correct, target=.95, min_admitted=100)
    test_score = probabilities(test["logits"], temperature).max(1)
    return {"threshold": cutoff, **accepted_counts(admission_mask(test_score, cutoff),
                                                   test["predictions"] == test["targets"])}


def saved_calibration_signals(archive, count, max_q):
    keys = ("nearest_distance_squared", "q")
    present = [key for key in keys if key in archive]
    if not present:
        return None
    if len(present) != len(keys):
        raise ValueError("Incomplete saved calibration signals")
    distances, q = (archive[key] for key in keys)
    for values in (distances, q):
        if (values.shape != (count,) or values.dtype != np.float32
                or not np.isfinite(values).all() or np.any(values < 0)):
            raise ValueError("Invalid saved calibration signals")
    if np.any(q > max_q) or np.any(q != np.floor(q)):
        raise ValueError("Invalid saved calibration similarity counts")
    return distances, q


def replay_calibration(dataset, device, reference, calibration, normalization):
    embeddings = torch.as_tensor(reference["embeddings"], dtype=torch.float32)
    mean = embeddings.mean()
    std = embeddings.std(correction=1).clamp_min(torch.finfo(torch.float32).eps)
    if normalization is not None:
        verify_close((float(mean), float(std)), normalization, "recorded embedding normalization")
        mean, std = normalization
    namespace = notebook_definitions(NOTEBOOKS[dataset], (
        "exact_squared_l2_neighbors", "consecutive_correct_match_count", "similarity_distance_signals",
    ), {
        "np": np, "torch": torch, "DEVICE": device, "reference": reference,
        "reference_embeddings": ((embeddings - mean) / std).numpy(),
        "neighbors": int(np.bincount(reference["targets"]).max()) + 1,
    })
    query = (torch.as_tensor(calibration["embeddings"], dtype=torch.float32) - mean) / std
    distances, _, similarities = namespace["similarity_distance_signals"](query.numpy(), calibration["predictions"])
    return distances[:, 0], similarities


def top_count_errors(scores, correct, count):
    """Evaluate an exact rank budget with a uniform draw at a partially used tie."""
    if count == 0:
        return {"expected_errors": 0., "min_errors": 0, "max_errors": 0, "partial_tie_size": 0}
    cutoff = np.partition(scores, len(scores) - count)[len(scores) - count]
    above, tied = scores > cutoff, scores == cutoff
    fixed_errors = int((above & ~correct).sum())
    taken = count - int(above.sum())
    tied_count = int(tied.sum())
    tied_errors = int((tied & ~correct).sum())
    return {
        "expected_errors": fixed_errors + taken * tied_errors / tied_count,
        "min_errors": fixed_errors + max(0, taken - (tied_count - tied_errors)),
        "max_errors": fixed_errors + min(taken, tied_errors),
        "partial_tie_size": tied_count if taken < tied_count else 0,
    }


def compare_matched_selection(predictions, correct, temperature_scores, sdm_admitted, calibration_matches):
    frozen = matched_temperature_admitted(predictions, temperature_scores, calibration_matches)
    classes = []
    for label, match in enumerate(calibration_matches):
        mask = predictions == label
        count = int((mask & sdm_admitted).sum())
        classes.append({
            "predicted_class": label, "calibration_match": match,
            "test_sdm": accepted_counts(mask & sdm_admitted, correct),
            "test_frozen_temperature": accepted_counts(mask & frozen, correct),
            "test_exact_count_temperature": top_count_errors(temperature_scores[mask], correct[mask], count),
        })
    return {
        "test_sdm": accepted_counts(sdm_admitted, correct),
        "test_frozen_temperature": accepted_counts(frozen, correct),
        "test_exact_count_temperature": {key: sum(row["test_exact_count_temperature"][key] for row in classes)
                                         for key in ("expected_errors", "min_errors", "max_errors")},
        "by_predicted_class": classes,
    }


def fit_sdm_rule(namespace, calibration, distances, q):
    predictions = calibration["predictions"]
    logits = calibration["logits"]
    labels = calibration["targets"]
    cdfs = namespace["build_class_distance_cdfs"](distances, q, labels, logits.shape[1])
    quantiles = namespace["conservative_distance_quantile"](distances, cdfs)
    probabilities = namespace["sdm_activation"](logits, q, quantiles)
    q_prime = namespace["rescaled_similarity"](q, probabilities[np.arange(len(predictions)), predictions])
    region = namespace["fit_high_reliability_region"](probabilities, q_prime, labels)
    admitted = namespace["apply_high_reliability_region"](probabilities, q_prime, predictions, region)
    return cdfs, region, admitted, probabilities, q_prime


def audit(root, data, dataset, replay_sdm=False, *, match_coverage=False, epochs=1, normalization=None,
          rebuild_neighbors=False, class_specific_support=None):
    if class_specific_support is not None and class_specific_support < 1:
        raise ValueError("Class-specific calibration support must be positive")
    replay_sdm = replay_sdm or match_coverage or rebuild_neighbors or class_specific_support is not None
    names = ("best_checkpoint.pt", "split_indices.npz", "reference_outputs.npz", "calibration_outputs.npz",
             "test_outputs.npz", "experiment_metadata_full.json", "test_individual_results_full.csv.gz",
             "temperature_fits_full.csv", "test_hr_metrics_full.csv", "test_reliability_metrics_full.csv")
    paths = {name: root / name for name in names}
    metadata = json.loads(paths["experiment_metadata_full.json"].read_text())
    checkpoint = torch.load(paths["best_checkpoint.pt"], map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    history = checkpoint["history"]
    if (metadata["status"] != "complete_benchmark" or metadata["config"] != config
            or metadata["class_names"] != checkpoint["class_names"] or not checkpoint["training_complete"]
            or config["dataset"] != dataset or config["epochs"] != checkpoint["completed_epochs"]
            or config["epochs"] != epochs or [row["epoch"] for row in history] != list(range(1, epochs + 1))
            or config["seed"] != 42 or config["run_mode"] != "benchmark"):
        raise ValueError(f"Expected a completed {epochs}-epoch benchmark for {dataset}")
    train_n, test_n = COUNTS[dataset]
    spec = DATASETS[dataset]
    classes = spec.classes
    small, large = 25 * classes, 100 * classes
    train_reference = train_n - small - large
    expected_sizes = {"train_reference": train_reference, "validation": small,
                      "standard_calibration": small, "enlarged_calibration": large, "test": test_n}
    if (len(metadata["class_names"]) != classes or metadata["split_sizes"] != expected_sizes
            or any(row["train"]["examples"] != train_reference or row["validation"]["examples"] != small
                   for row in history)):
        raise ValueError(f"Unexpected full-dataset population for {dataset}")
    verify_close(max(row["validation"]["top1_accuracy"] for row in history),
                 metadata["best_validation_accuracy"], "validation")

    development, official_test = (load_dataset(spec, data, train=train, transform=None, download=False)
                                  for train in (True, False))
    train_labels, labels = (np.asarray(dataset_.targets) for dataset_ in (development, official_test))
    if (len(train_labels), len(labels)) != (train_n, test_n):
        raise ValueError(f"Unexpected official source size for {dataset}")
    seen = {image.tobytes() for image in np.asarray(development.data)}
    exact_pixel_matches = sum(image.tobytes() in seen for image in np.asarray(official_test.data))
    del development, official_test, seen
    with np.load(paths["split_indices.npz"], allow_pickle=False) as manifest:
        splits = dict(manifest)
    verify_splits(splits, train_labels, classes)
    with np.load(paths["reference_outputs.npz"], allow_pickle=False) as reference, \
            np.load(paths["calibration_outputs.npz"], allow_pickle=False) as exported, \
            np.load(paths["test_outputs.npz"], allow_pickle=False) as final:
        checkpoint_policy(reference, splits["train"], train_labels[splits["train"]], "reference",
                          classes=classes, embeddings=True)
        checkpoint_policy(exported, splits["enlarged"], train_labels[splits["enlarged"]], "calibration",
                          classes=classes, embeddings=True)
        checkpoint_policy(final, np.arange(test_n), labels, "test", classes=classes)
        calibration = {key: exported[key] for key in ("logits", "predictions", "targets")}
        test = {key: final[key] for key in ("logits", "predictions", "targets", "probabilities")}
        if replay_sdm:
            max_q = np.bincount(train_labels[splits["train"]], minlength=classes).max()
            saved_signals = saved_calibration_signals(exported, large, max_q)
            if saved_signals is None or rebuild_neighbors:
                if normalization is None and "embedding_normalization" in metadata:
                    stats = metadata["embedding_normalization"]
                    normalization = (stats["global_mean"], stats["global_sample_std"])
                replay_reference = {key: reference[key] for key in ("embeddings", "targets", "predictions")}
                cal_distances, cal_q = replay_calibration(
                    dataset, torch.device(config["device"]), replay_reference,
                    {**calibration, "embeddings": exported["embeddings"]}, normalization,
                )
                if saved_signals is not None and not all(np.array_equal(a, b) for a, b in
                                                         zip((cal_distances, cal_q), saved_signals, strict=True)):
                    raise ValueError("Rebuilt neighbors disagree with saved calibration signals")
            else:
                cal_distances, cal_q = saved_signals
    rows = read_csv(paths["test_individual_results_full.csv.gz"])
    for name, actual in (("test_index", np.arange(test_n)), ("true_class_id", labels),
                         ("predicted_class_id", test["predictions"])):
        if not np.array_equal([int(row[name]) for row in rows], actual):
            raise ValueError(f"Per-image results disagree on {name}")
    correct = labels == test["predictions"]
    if not np.array_equal([r["correct"] == "True" for r in rows], correct):
        raise ValueError("Per-image correctness does not reconcile")

    methods = ("softmax", *(f"{name}_{track}" for track in TRACKS for name in ("temperature", "sdm")))
    metrics = index(read_csv(paths["test_reliability_metrics_full.csv"]), "method", methods)
    temps = index(read_csv(paths["temperature_fits_full.csv"]), "track", TRACKS)
    regions = index(read_csv(paths["test_hr_metrics_full.csv"]), "track", TRACKS)
    fits = index(metadata["fit_summary"], "track", TRACKS)
    namespace = metric_functions()
    probabilities = {"softmax": test["probabilities"]}
    predictions = test["predictions"]
    position = np.arange(test_n)
    verify_close(probabilities["softmax"][position, predictions],
                 [float(row["softmax_confidence"]) for row in rows], "softmax confidence")
    similarity = np.array([float(row["q"]) for row in rows], dtype=np.float32)
    if replay_sdm:
        nearest = np.array([float(row["nearest_distance_squared"]) for row in rows], dtype=np.float32)
    frozen = {}
    matched = {}
    local = {}
    for track in TRACKS:
        mask = np.isin(splits["enlarged"], splits["standard"]) if track == "standard_25" else np.ones(large, dtype=bool)
        cal = {key: value[mask] for key, value in calibration.items()}
        temperature = float(temps[track]["temperature"])
        independent = namespace["fit_temperature"](cal["logits"], cal["targets"])["temperature"]
        verify_close(temperature, independent, f"temperature {track}")
        probabilities[f"temperature_{track}"] = namespace["temperature_probabilities"](test["logits"], temperature)
        verify_close(probabilities[f"temperature_{track}"][position, predictions],
                     [float(row[f"{track}_temperature_confidence"]) for row in rows],
                     f"{track} temperature confidence")
        distances = np.array([float(row[f"{track}_d"]) for row in rows], dtype=np.float32)
        sdm = namespace["sdm_activation"](test["logits"], similarity, distances)
        probabilities[f"sdm_{track}"] = sdm
        verify_close(sdm[position, predictions], [float(row[f"{track}_sdm_confidence"]) for row in rows],
                     f"{track} SDM confidence")
        admitted = np.array([row[f"{track}_hr_admitted"] == "True" for row in rows])
        counts = accepted_counts(admitted, correct)
        found = regions[track]["region_found_on_calibration"] == "True"
        if replay_sdm:
            cdfs, cal_region, cal_admitted, cal_sdm, cal_q_prime = fit_sdm_rule(
                namespace, cal, cal_distances[mask], cal_q[mask]
            )
            verify_close(namespace["conservative_distance_quantile"](nearest, cdfs), distances,
                         f"{track} replayed test distance quantiles")
            test_q_prime = namespace["rescaled_similarity"](similarity, sdm[position, predictions])
            reconstructed = namespace["apply_high_reliability_region"](sdm, test_q_prime, predictions, cal_region)
            if cal_region["found"] != found or not np.array_equal(reconstructed, admitted):
                raise ValueError(f"Replayed SDM region or test admissions disagree for {track}")
            if found:
                verify_close(cal_region["q_prime_min"], fits[track]["q_prime_min"], f"{track} replayed similarity floor")
            if match_coverage or class_specific_support is not None:
                cal_pred = cal["predictions"]
                cal_temperature = namespace["temperature_probabilities"](cal["logits"], temperature)
                cal_indices = np.arange(len(cal_pred))
                cal_scores = cal_temperature[cal_indices, cal_pred]
                test_temperature = probabilities[f"temperature_{track}"][position, predictions]
            if match_coverage:
                matches = match_by_predicted_class(cal_pred, cal_scores, cal_admitted, classes)
                matched[track] = compare_matched_selection(predictions, correct, test_temperature, admitted, matches)
            if class_specific_support is not None:
                candidates = cutoff_candidates(cal_sdm, cal_q_prime, cal["targets"], namespace["TARGET_ALPHA"],
                                               namespace["upstream_empirical_quantile"])
                gates = local_gates(candidates, classes, class_specific_support)
                cal_local = local_admitted(cal_pred, cal_q_prime, cal_sdm[cal_indices, cal_pred], gates)
                test_local = local_admitted(predictions, test_q_prime, sdm[position, predictions], gates)
                matches = match_by_predicted_class(cal_pred, cal_scores, cal_local, classes)
                local[track] = {
                    "calibration_admissions": accepted_counts(cal_local, cal_pred == cal["targets"]),
                    "supported_classes": {name: gate for name, gate in zip(metadata["class_names"], gates, strict=True)
                                          if gate is not None},
                    **compare_matched_selection(predictions, correct, test_temperature, test_local, matches),
                }
        if (counts["admitted"] != int(regions[track]["test_admitted"])
                or found != fits[track]["finite_hr_region"] or (counts["admitted"] and not found)):
            raise ValueError(f"SDM region and saved test admissions disagree for {track}")
        if counts["admitted"]:
            q_prime = np.array([float(row[f"{track}_q_prime"]) for row in rows], dtype=np.float32)
            if (np.any(sdm[position, predictions][admitted] < np.float32(.95))
                    or np.any(q_prime[admitted] < np.float32(fits[track]["q_prime_min"]))):
                raise ValueError(f"SDM admitted a patch outside its frozen region for {track}")
            verify_close(counts["correct_admitted"] / counts["admitted"],
                         float(regions[track]["test_accuracy_when_admitted"]), f"SDM admitted accuracy {track}")
        frozen[track] = {
            "calibration_count": int(mask.sum()), "temperature": temperature,
            "softmax": make_baseline(cal, test, 1., namespace),
            "temperature_softmax": make_baseline(cal, test, temperature, namespace),
            "sdm": {"region_found": found, **counts},
        }

    quality = []
    edges = np.linspace(0, 1, 16)
    for method, values in probabilities.items():
        confidence = values[position, predictions]
        source = metrics[method]
        error = 1 - confidence
        bins = [(confidence > low) & (confidence <= high) for low, high in zip(edges[:-1], edges[1:])]
        ece = sum(bin_.mean() * abs(correct[bin_].mean() - confidence[bin_].mean()) for bin_ in bins if bin_.any())
        if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
            raise ValueError(f"Invalid confidence values for {method}")
        checked = {
            "accuracy": correct.mean(), "error_auroc": auc(error[~correct], error[correct]),
            "aurc": grouped_aurc(confidence, correct), "ece_15": ece,
            "nll": -np.log(np.clip(values[position, labels], 1e-12, 1)).mean(),
        }
        for key, value in checked.items():
            verify_close(value, float(source[key]), f"{method}/{key}")
        quality.append({"method": method, **{key: float(source[key]) for key in
                                            ("accuracy", "error_auroc", "aurc", "ece_15", "nll")}})
    return {
        "dataset": dataset, "seed": config["seed"], "epochs": config["epochs"], "model": config["model_name"],
        "splits": metadata["split_sizes"], "test_correct": int(correct.sum()),
        "test_exact_development_pixel_matches": exact_pixel_matches,
        "quality": quality, "frozen_rules": frozen,
        **({"matched_selection": matched} if match_coverage else {}),
        **({"class_specific_selection": local} if class_specific_support is not None else {}),
        "artifacts": {name: fingerprint(path) for name, path in paths.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar10", type=Path)
    parser.add_argument("--svhn", type=Path)
    parser.add_argument("--run", nargs=2, metavar=("DATASET", "DIRECTORY"),
                        help="Audit one notebook benchmark instead of the CIFAR-10 and SVHN pair.")
    parser.add_argument("--epochs", type=int, default=1, help="Expected training budget for each run.")
    parser.add_argument("--data", required=True, type=Path, help="Directory containing the official dataset roots")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replay-sdm", action="store_true",
                        help="Rebuild the SDM rule, using saved calibration signals when available.")
    parser.add_argument("--rebuild-neighbors", action="store_true",
                        help="Rerun the calibration neighbor search using the recorded backend and replay the rule.")
    parser.add_argument("--match-coverage", action="store_true",
                        help="Replay SDM and compare temperature selection at matched per-class admission budgets.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Expected a positive epoch count.")
    if args.run:
        dataset, directory = args.run
        if dataset not in COUNTS or args.cifar10 or args.svhn:
            parser.error(f"Use --run with one of {', '.join(COUNTS)} and no paired inputs.")
        runs = ((dataset, Path(directory)),)
    else:
        if not args.cifar10 or not args.svhn:
            parser.error("Use --run DATASET DIRECTORY or provide both --cifar10 and --svhn.")
        runs = (("cifar10", args.cifar10), ("svhn", args.svhn))
    results = [audit(root, args.data, key, args.replay_sdm, match_coverage=args.match_coverage,
                     epochs=args.epochs, rebuild_neighbors=args.rebuild_neighbors)
               for key, root in runs]
    with args.output.open("x") as stream:
        json.dump({"results": results}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
