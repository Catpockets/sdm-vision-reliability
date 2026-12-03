"""Measure SDM selection sensitivity to balanced redraws from saved calibration pools."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_id_one_epoch import audit, compare_matched_selection, fit_sdm_rule, make_baseline, read_csv
from audit_subset_sdm_regions import cutoff_candidates
from evaluate_class_local_sdm import local_admitted, local_gates, match_by_predicted_class
from shift_metrics import metric_functions

DRAW_SEEDS = tuple(range(30))
DRAW_BUDGETS = (25, 50, 75)
MIN_LOCAL_SUPPORT = 20


def balanced_draws(labels, seed):
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    initial = [rng.choice(ids, DRAW_BUDGETS[0], replace=False) for ids in members]
    ordered = [np.r_[start, rng.permutation(np.setdiff1d(ids, start, assume_unique=True))]
               for ids, start in zip(members, initial, strict=True)]
    return {budget: np.sort(np.concatenate([ids[:budget] for ids in ordered])) for budget in DRAW_BUDGETS}


def describe_infeasibility(candidates, classes):
    if any(candidate["passing_classes"] == classes for candidate in candidates):
        raise ValueError("Found a shared cutoff in a draw marked infeasible")
    never_passed = [label for label in range(classes) if not any(
        row["classes"][label]["status"] == "pass" for row in candidates
    )]
    joint_floors = [min(item["lower_tail_score"] for item in row["classes"]) for row in candidates
                    if all(item["retained"] for item in row["classes"])]
    return {
        "classes_without_any_passing_cutoff": never_passed,
        "most_classes_passing_together": max((row["passing_classes"] for row in candidates), default=0),
        "best_all_class_lower_tail_score": max(joint_floors, default=None),
    }


def evaluate_draw(namespace, calibration, test, positions, seed, *, diagnose_rules=False, class_specific=False):
    cal = {key: values[positions] for key, values in calibration.items()}
    cdfs, region, cal_admitted, cal_probabilities, cal_q_prime = fit_sdm_rule(
        namespace, cal, cal["nearest_distance_squared"], cal["q"],
    )
    temperature = namespace["fit_temperature"](cal["logits"], cal["targets"])["temperature"]
    temperature_probability = namespace["temperature_probabilities"]
    cal_predictions, test_predictions = cal["predictions"], test["predictions"]
    cal_pos, test_pos = np.arange(len(cal_predictions)), np.arange(len(test_predictions))
    cal_confidence = temperature_probability(cal["logits"], temperature)[cal_pos, cal_predictions]
    matches = match_by_predicted_class(cal_predictions, cal_confidence, cal_admitted, cal["logits"].shape[1])

    quantiles = namespace["conservative_distance_quantile"](test["nearest_distance_squared"], cdfs)
    probabilities = namespace["sdm_activation"](test["logits"], test["q"], quantiles)
    q_prime = namespace["rescaled_similarity"](test["q"], probabilities[test_pos, test_predictions])
    admitted = namespace["apply_high_reliability_region"](probabilities, q_prime, test_predictions, region)
    test_confidence = temperature_probability(test["logits"], temperature)[test_pos, test_predictions]
    comparison = compare_matched_selection(test_predictions, test_predictions == test["targets"],
                                           test_confidence, admitted, matches)
    result = {
        "draw_seed": seed,
        "calibration_ids_sha256": hashlib.sha256(cal["dataset_indices"].astype("<i8").tobytes()).hexdigest(),
        "temperature": temperature,
        "region_found": region["found"],
        "calibration_admitted": int(cal_admitted.sum()),
        "test_global_temperature": make_baseline(cal, test, temperature, namespace),
        **{key: value for key, value in comparison.items() if key != "by_predicted_class"},
    }
    failed_shared = diagnose_rules and not region["found"]
    if class_specific or failed_shared:
        classes = cal["logits"].shape[1]
        candidates = cutoff_candidates(cal_probabilities, cal_q_prime, cal["targets"],
                                       namespace["TARGET_ALPHA"], namespace["upstream_empirical_quantile"])
        if failed_shared:
            candidates = list(candidates)
        gates = local_gates(candidates, classes, MIN_LOCAL_SUPPORT)
        local_cal = local_admitted(cal_predictions, cal_q_prime, cal_probabilities[cal_pos, cal_predictions], gates)
        local_test = local_admitted(test_predictions, q_prime, probabilities[test_pos, test_predictions], gates)
        local_matches = match_by_predicted_class(cal_predictions, cal_confidence, local_cal, classes)
        local_comparison = compare_matched_selection(test_predictions, test_predictions == test["targets"],
                                                     test_confidence, local_test, local_matches)
        local_gates_by_class = {str(label): gate for label, gate in enumerate(gates) if gate is not None}
        if failed_shared:
            result["failure_analysis"] = {
                **describe_infeasibility(candidates, classes),
                "class_specific_gates": local_gates_by_class,
                "calibration_class_specific_admitted": int(local_cal.sum()),
                "test_class_specific": local_comparison["test_sdm"],
                "test_exact_count_temperature": local_comparison["test_exact_count_temperature"],
            }
        if class_specific:
            result["class_specific_selection"] = {
                "gates": local_gates_by_class,
                "calibration_admitted": int(local_cal.sum()),
                **{key: value for key, value in local_comparison.items() if key != "by_predicted_class"},
            }
    return result, admitted


def summarize_draws(draws):
    counts = [row["test_sdm"]["admitted"] for row in draws]
    differences = []
    global_without_sdm = []
    for row, count in zip(draws, counts, strict=True):
        if count:
            sdm_errors = count - row["test_sdm"]["correct_admitted"]
            differences.append(row["test_exact_count_temperature"]["expected_errors"] - sdm_errors)
        else:
            global_without_sdm.append(row["test_global_temperature"])
    return {
        "draws": len(draws),
        "regions_found": sum(row["region_found"] for row in draws),
        "nonempty_test_admissions": len(differences),
        "sdm_fewer_expected_errors": sum(delta > 0 for delta in differences),
        "equal_expected_errors": sum(delta == 0 for delta in differences),
        "temperature_fewer_expected_errors": sum(delta < 0 for delta in differences),
        "empty_sdm_with_global_temperature_admissions": sum(row["admitted"] > 0 for row in global_without_sdm),
        "empty_sdm_with_global_temperature_at_95_precision": sum(
            row["admitted"] > 0 and row["correct_admitted"] / row["admitted"] >= .95 for row in global_without_sdm
        ),
        "min_test_admitted": min(counts),
        "median_test_admitted": float(np.median(counts)),
        "max_test_admitted": max(counts),
    }


def run(root, data, dataset, *, diagnose_rules=False):
    with np.load(root / "calibration_outputs.npz", allow_pickle=False) as exported:
        keys = ("logits", "targets", "predictions", "dataset_indices", "nearest_distance_squared", "q")
        if not set(keys) <= set(exported.files):
            raise ValueError("Use a fresh calibration export with saved nearest distances and similarity counts.")
        calibration = {key: exported[key] for key in keys}
    original = audit(root, data, dataset, match_coverage=True)
    with np.load(root / "test_outputs.npz", allow_pickle=False) as exported:
        test = {key: exported[key] for key in ("logits", "targets", "predictions")}
    rows = read_csv(root / "test_individual_results_full.csv.gz")
    for key in ("nearest_distance_squared", "q"):
        test[key] = np.asarray([float(row[key]) for row in rows], dtype=np.float32)
    with np.load(root / "split_indices.npz", allow_pickle=False) as split:
        standard = np.flatnonzero(np.isin(calibration["dataset_indices"], split["standard"]))

    namespace = metric_functions()
    references = {}
    for track, ids in (("standard_25", standard), ("enlarged_100", np.arange(len(calibration["targets"])))):
        reference, mask = evaluate_draw(namespace, calibration, test, ids, None)
        expected = original["matched_selection"][track]
        if (not np.array_equal(mask, [row[f"{track}_hr_admitted"] == "True" for row in rows])
                or any(reference[key] != expected[key] for key in expected if key != "by_predicted_class")
                or reference["test_global_temperature"] != original["frozen_rules"][track]["temperature_softmax"]):
            raise ValueError(f"Original {track} calibration did not reproduce for {dataset}")
        references[track] = reference
    draws = {budget: [] for budget in DRAW_BUDGETS}
    for seed in DRAW_SEEDS:
        for budget, ids in balanced_draws(calibration["targets"], seed).items():
            result, _ = evaluate_draw(namespace, calibration, test, ids, seed, diagnose_rules=diagnose_rules)
            draws[budget].append(result)
    result = {
        "dataset": dataset,
        "training_seed": original["seed"],
        "training_epochs": original["epochs"],
        "test_count": original["splits"]["test"],
        "calibration_pool_count": original["splits"]["enlarged_calibration"],
        "source_artifacts_sha256": original["artifacts"],
    }
    if diagnose_rules:
        metadata = json.loads((root / "experiment_metadata_full.json").read_text())
        return {
            **result,
            "class_names": metadata["class_names"],
            "failed_shared_rules": [
                {"labels_per_class": budget, "draw_seed": row["draw_seed"],
                 "calibration_ids_sha256": row["calibration_ids_sha256"],
                 "test_global_temperature": row["test_global_temperature"], **row["failure_analysis"]}
                for budget, rows in draws.items() for row in rows if "failure_analysis" in row
            ],
        }
    return {
        **result,
        "original_calibrations": references,
        "redraws_by_labels_per_class": {
            str(budget): {"summary": summarize_draws(results), "draws": results}
            for budget, results in draws.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar10", required=True, type=Path)
    parser.add_argument("--svhn", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="Directory containing the official dataset roots")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--diagnose-rules", action="store_true",
                        help="Analyze failed shared SDM rules and class-specific recovery.")
    args = parser.parse_args()
    results = [run(root, args.data, dataset, diagnose_rules=args.diagnose_rules)
               for dataset, root in (("cifar10", args.cifar10), ("svhn", args.svhn))]
    report = {"draw_budgets": list(DRAW_BUDGETS), "results": results}
    if args.diagnose_rules:
        report["minimum_class_specific_support"] = MIN_LOCAL_SUPPORT
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
