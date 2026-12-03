"""Compare class-specific and shared SDM cutoffs on verified CIFAR-100 subsets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from audit_subset_sdm_regions import cutoff_candidates
from cifar100_subsets import TARGET, summarize_admissions
from evaluate_subset_cascade import TRACKS, load_calibration_replay, threshold_at_budget, verify_file
from shift_metrics import admission_mask, fingerprint

SUPPORT_LEVELS = (1, 20)


def local_gates(candidates, class_count, minimum_support):
    """Choose each class's lowest feasible cutoff under the original lower-tail rule."""
    gates = [None] * class_count
    remaining = set(range(class_count))
    for row in candidates:
        for label in tuple(remaining):
            candidate = row["classes"][label]
            if candidate["status"] == "pass" and candidate["retained"] >= minimum_support:
                gates[label] = {"q_prime_min": row["cutoff"], "score_min": candidate["lower_tail_score"],
                                "calibration_support": candidate["retained"]}
                remaining.remove(label)
        if not remaining:
            break
    return gates


def local_admitted(predictions, q_prime, confidence, gates):
    q_min = np.array([gate["q_prime_min"] if gate is not None else np.inf for gate in gates])
    score_min = np.array([gate["score_min"] if gate is not None else np.inf for gate in gates])
    return (q_prime >= q_min[predictions]) & (confidence >= score_min[predictions])


def match_by_predicted_class(predictions, confidence, target_admitted, class_count):
    """Freeze temperature thresholds using the closest attainable count per predicted class."""
    matches = []
    for label in range(class_count):
        members = predictions == label
        scores = confidence[members]
        target = int((target_admitted & members).sum())
        cutoff = threshold_at_budget(scores, target)
        matches.append({
            "threshold": cutoff, "sdm_admitted": target,
            "temperature_admitted": int(admission_mask(scores, cutoff).sum()),
            "predicted_calibration_count": int(members.sum()),
        })
    return matches


def matched_temperature_admitted(predictions, confidence, matches):
    cutoffs = np.array([gate["threshold"] if gate["threshold"] is not None else np.inf for gate in matches])
    return confidence >= cutoffs[predictions]


def freeze(subsets, plan, provenance, routing, device):
    all_gates = {}
    for number, draw in enumerate(plan["draws"], 1):
        reference_sha = routing["calibration_budgets"][str(number)]["artifacts_sha256"]["reference.npz"]
        namespace, policies, calibration, hashes = load_calibration_replay(
            subsets, provenance, number, draw, device, reference_hash=reference_sha
        )
        labels = calibration["targets"]
        tracks, matched_temperature = {}, {}
        for track, mask in zip(TRACKS, (calibration["standard_mask"], np.ones(len(labels), dtype=bool)), strict=True):
            signals = policies[track]["calibration_signals"]
            candidates = list(cutoff_candidates(
                signals["probabilities"], signals["q_prime"], labels[mask],
                TARGET, namespace["upstream_empirical_quantile"],
            ))
            tracks[track] = {
                f"sdm_local_min{support}": local_gates(candidates, len(draw["class_ids"]), support)
                for support in SUPPORT_LEVELS
            }
            predictions = calibration["predictions"][mask]
            positions = np.arange(len(predictions))
            scores = signals["probabilities"][positions, predictions]
            temperature = namespace["temperature_probabilities"](
                calibration["logits"][mask], policies[track]["temperature"]
            )[positions, predictions]
            matched_temperature[track] = {}
            for support in SUPPORT_LEVELS:
                local = tracks[track][f"sdm_local_min{support}"]
                admitted = local_admitted(predictions, signals["q_prime"], scores, local)
                matched_temperature[track][f"temperature_matched_min{support}"] = match_by_predicted_class(
                    predictions, temperature, admitted, len(draw["class_ids"])
                )
        all_gates[str(number)] = {
            "calibration_artifacts_sha256": hashes, "tracks": tracks, "matched_temperature": matched_temperature,
        }
    return all_gates


def evaluate(subsets, plan, provenance, screened, frozen):
    rows, class_rows, all_predictions = [], [], {}
    screening = {entry["draw"]: entry["excluded_test_ids"] for entry in screened["screening"]}
    for number, draw in enumerate(plan["draws"], 1):
        folder = subsets / f"draw-{number}"
        path = folder / "test_predictions.npz"
        key = str(path.relative_to(subsets))
        file_hash = verify_file(path, provenance["sha256"][key])
        if file_hash != screened["source_artifact_sha256"][key]:
            raise ValueError(f"Screened evidence uses a different test export for draw {number}")
        with np.load(path) as test:
            predictions, labels, ids = test["predictions"], test["labels"], test["dataset_indices"]
            class_ids = np.asarray(draw["class_ids"])
            if (not np.array_equal(predictions, test["logits"].argmax(1))
                    or not np.array_equal(class_ids[labels], test["fine_labels"])
                    or len(np.unique(ids)) != len(ids)):
                raise ValueError(f"Invalid test export for draw {number}")
            excluded = np.asarray(screening[number], dtype=int)
            seen = np.isin(ids, excluded)
            if seen.sum() != len(excluded):
                raise ValueError(f"Unknown or repeated screened image IDs in draw {number}")
            masks = {}
            for track in TRACKS:
                q_prime = test[f"{track}_q_prime"]
                confidence = test[f"{track}_sdm_identity_confidence"]
                routes = {
                    "sdm_shared": test[f"{track}_sdm_identity_admitted"],
                    "temperature_global": test[f"{track}_temperature_admitted"],
                }
                for name, gates in frozen[str(number)]["tracks"][track].items():
                    routes[name] = local_admitted(predictions, q_prime, confidence, gates)
                temperature = test[f"{track}_temperature_confidence"]
                for name, matches in frozen[str(number)]["matched_temperature"][track].items():
                    routes[name] = matched_temperature_admitted(predictions, temperature, matches)
                # The retrospective comparison uses eligible test confidence ranks and
                # the SDM call budget, with no test labels in the matching inputs.
                for support in SUPPORT_LEVELS:
                    target = routes[f"sdm_local_min{support}"]
                    retrospective = match_by_predicted_class(
                        predictions[~seen], temperature[~seen], target[~seen], len(class_ids)
                    )
                    routes[f"temperature_retrospective_min{support}"] = matched_temperature_admitted(
                        predictions, temperature, retrospective
                    )
                for method, admitted in routes.items():
                    if admitted.dtype != bool:
                        raise ValueError(f"Invalid admission mask for draw {number}, {track}/{method}")
                    masks[f"{track}_{method}_admitted"] = admitted
                    fields = {"draw": number, "track": track, "method": method}
                    rows.append(fields | summarize_admissions(predictions, labels, admitted, seen))
                    for label, name in enumerate(draw["class_names"]):
                        members = predictions == label
                        counts = summarize_admissions(predictions[members], labels[members], admitted[members], seen[members])
                        class_rows.append(fields | {"predicted_class": name} | counts)
            all_predictions[number] = {
                "dataset_indices": ids, "fine_labels": class_ids[labels], "fine_predictions": class_ids[predictions],
                "seen_train_or_calibration_pixels": seen, **masks,
            }
    return rows, class_rows, all_predictions


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(subsets, routing_path, screened_path, output, device):
    provenance = json.loads((subsets / "verified-results.json").read_text())
    plan_path = subsets / "plan.json"
    plan_hash = verify_file(plan_path, provenance["sha256"]["plan.json"])
    plan = json.loads(plan_path.read_text())
    routing = json.loads(routing_path.read_text())
    if (plan["mode"] != "benchmark" or len(plan["draws"]) != 5 or plan["draws"] != provenance["draws"]
            or routing["primary_plan_sha256"] != plan_hash or routing["primary_revision"] != provenance["candidate"]):
        raise ValueError("Expected the five verified subset draws and their matching calibration replay")
    policies = freeze(subsets, plan, provenance, routing, device)
    output.mkdir(parents=True, exist_ok=False)
    frozen_path = output / "frozen-policies.json"
    frozen_path.write_text(json.dumps({
        "target_alpha": TARGET, "minimum_retained_true_class_support": SUPPORT_LEVELS,
        "subset_plan_sha256": plan_hash, "routing_sha256": fingerprint(routing_path), "draws": policies,
    }, indent=2, allow_nan=False) + "\n")

    # Test inputs are opened after all cutoffs have been fixed and written.
    screened = json.loads(screened_path.read_text())
    if screened["source_plan_sha256"] != plan_hash or screened["training_candidate"] != provenance["candidate"]:
        raise ValueError("Expected a screening receipt for the same subset runs")
    rows, class_rows, individuals = evaluate(subsets, plan, provenance, screened, policies)
    (output / "results.json").write_text(json.dumps({
        "frozen_policies_sha256": fingerprint(frozen_path), "screening_receipt_sha256": fingerprint(screened_path),
        "scope": "Exploratory clean CIFAR-100 evaluation using previously inspected test images.",
        "temperature_controls": {
            "matched": "Predicted-class confidence cutoffs matched on calibration and frozen before test scoring.",
            "retrospective": "Predicted-class budget matched on eligible unlabeled test scores as a ranking sensitivity.",
        },
        "rows": rows, "predicted_class_rows": class_rows,
    }, indent=2, allow_nan=False) + "\n")
    write_csv(output / "selective.csv", rows)
    write_csv(output / "by-predicted-class.csv", class_rows)
    for number, predictions in individuals.items():
        np.savez_compressed(output / f"draw-{number}.npz", **predictions)
    print(f"Wrote {len(rows)} policy rows and {len(class_rows)} predicted-class rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("subsets", "routing-evidence", "screened-evidence", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.subsets, args.routing_evidence, args.screened_evidence, args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
