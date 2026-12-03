"""Explain which classwise requirements blocked the saved CIFAR-100 SDM regions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_subset_cascade import TRACKS, load_calibration_replay, verify_file
from cifar100_subsets import TARGET
from shift_metrics import fingerprint


def cutoff_candidates(probabilities, q_prime, labels, alpha, empirical_quantile):
    """Replay the existing rule while distinguishing absent classes from low class scores."""
    width = probabilities.shape[1]
    for cutoff in np.unique(q_prime[q_prime > 0]):
        selected = q_prime >= cutoff
        classes = []
        for label in range(width):
            values = probabilities[selected & (labels == label), label]
            threshold = float(np.float32(empirical_quantile(values, 1 - alpha))) if len(values) else None
            classes.append({
                "retained": len(values), "lower_tail_score": threshold,
                "status": ("missing_support" if threshold is None
                           else "low_score" if np.float32(threshold) < np.float32(alpha) else "pass"),
            })
        yield {"cutoff": float(cutoff), "retained": int(selected.sum()),
               "passing_classes": sum(row["status"] == "pass" for row in classes), "classes": classes}


def diagnose_track(namespace, policy, labels, predictions, names):
    signals = policy["calibration_signals"]
    q = signals["q"]
    d = namespace["conservative_distance_quantile"](signals["distance"], policy["cdfs"])
    candidates = list(cutoff_candidates(
        signals["probabilities"], signals["q_prime"], labels, TARGET, namespace["upstream_empirical_quantile"]
    ))
    feasible = next((row for row in candidates if row["passing_classes"] == len(names)), None)
    region = policy["region"]
    if (feasible is not None) != region["found"]:
        raise ValueError("Cutoff audit disagrees with the calibration region")
    if feasible is not None:
        np.testing.assert_allclose(feasible["cutoff"], region["q_prime_min"], rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose([r["lower_tail_score"] for r in feasible["classes"]],
                                   region["thresholds"], rtol=1e-5, atol=1e-7)

    # At equal pass counts keep the largest retained calibration population.
    best = max(candidates, key=lambda row: (row["passing_classes"], row["retained"]), default=None)
    complete = [row for row in candidates if all(item["retained"] for item in row["classes"])]
    floors = [min(item["lower_tail_score"] for item in row["classes"]) for row in complete]
    best_floor = max(floors, default=None)
    strongest = complete[floors.index(best_floor)] if complete else None
    final_complete = complete[-1] if complete else None
    next_cutoff = next((row for row in candidates if row["cutoff"] > final_complete["cutoff"]), None) if complete else None
    classes = []
    for label, name in enumerate(names):
        members = labels == label
        cutoff_rows = [row["classes"][label] for row in candidates]
        passes = sum(row["status"] == "pass" for row in cutoff_rows)
        missing = sum(row["status"] == "missing_support" for row in cutoff_rows)
        scores = [row["lower_tail_score"] for row in cutoff_rows if row["lower_tail_score"] is not None]
        classes.append({
            "class": name, "calibration_examples": int(members.sum()), "positive_q": int((q[members] > 0).sum()),
            "positive_d": int((d[members] > 0).sum()), "cdf_support": len(policy["cdfs"][label]),
            "passing_cutoffs": passes, "missing_support_cutoffs": missing,
            "low_score_cutoffs": len(candidates) - passes - missing,
            "highest_lower_tail_score": max(scores, default=None),
            "best_cutoff": best["classes"][label] if best is not None else None,
        })
    result = {
        "region_found": bool(region["found"]), "calibration_examples": len(labels),
        "positive_q": int((q > 0).sum()), "positive_d": int((d > 0).sum()),
        "positive_similarity_cutoffs": len(candidates),
        "most_passing_classes": best["passing_classes"] if best else 0,
        "diagnostic_cutoff": best["cutoff"] if best else None,
        "last_cutoff_with_all_classes": final_complete["cutoff"] if final_complete else None,
        "first_cutoff_after_losing_support": {
            "cutoff": next_cutoff["cutoff"],
            "missing_classes": [name for name, row in zip(names, next_cutoff["classes"], strict=True)
                                if row["status"] == "missing_support"],
        } if next_cutoff is not None else None,
        "best_joint_floor": {
            "cutoff": strongest["cutoff"], "retained": strongest["retained"], "score": best_floor,
            "limiting_classes": [name for name, row in zip(names, strongest["classes"], strict=True)
                                 if row["lower_tail_score"] == best_floor],
        } if strongest is not None else None,
        "classes": classes,
    }
    if strongest is not None:
        limiting = result["best_joint_floor"]
        selected = signals["q_prime"] >= limiting["cutoff"]
        details = []
        for index, name in enumerate(names):
            if name not in limiting["limiting_classes"]:
                continue
            kept = selected & (labels == index)
            predictions_by_class = np.bincount(predictions[kept], minlength=len(names))
            details.append({
                "class": name, "retained": int(kept.sum()),
                "below_alpha": int((signals["probabilities"][kept, index] < np.float32(TARGET)).sum()),
                "classifier_errors": {other: int(count) for j, (other, count) in
                                      enumerate(zip(names, predictions_by_class, strict=True)) if j != index and count},
            })
        limiting["details"] = details
    return result, candidates


def audit(subsets, routing_path, device):
    provenance = json.loads((subsets / "verified-results.json").read_text())
    plan_path = subsets / "plan.json"
    digest = verify_file(plan_path, provenance["sha256"]["plan.json"])
    plan = json.loads(plan_path.read_text())
    routing = json.loads(routing_path.read_text())
    if (routing["primary_plan_sha256"] != digest or provenance["draws"] != plan["draws"]
            or routing["primary_revision"] != provenance["candidate"] or plan["mode"] != "benchmark"):
        raise ValueError("Expected matching subset and calibration receipts")

    summaries, details = [], []
    for number, draw in enumerate(plan["draws"], 1):
        reference_hash = routing["calibration_budgets"][str(number)]["artifacts_sha256"]["reference.npz"]
        namespace, tracks, calibration, hashes = load_calibration_replay(
            subsets, provenance, number, draw, device, reference_hash=reference_hash
        )
        for track, mask in zip(TRACKS, (calibration["standard_mask"], np.ones(len(calibration["targets"]), dtype=bool))):
            result, candidates = diagnose_track(
                namespace, tracks[track], calibration["targets"][mask], calibration["predictions"][mask], draw["class_names"]
            )
            summaries.append({"draw": number, "track": track, "artifacts_sha256": hashes, **result})
            for candidate in candidates:
                for name, class_row in zip(draw["class_names"], candidate["classes"], strict=True):
                    details.append({"draw": number, "track": track, "cutoff": candidate["cutoff"],
                                    "class": name, **class_row})
    return {"target_alpha": TARGET, "subset_plan_sha256": digest, "routing_receipt_sha256": fingerprint(routing_path),
            "device": str(device), "tracks": summaries}, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subsets", type=Path, required=True)
    parser.add_argument("--routing-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    report, details = audit(args.subsets, args.routing_evidence, torch.device(args.device))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "regions.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.output / "cutoffs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("draw", "track", "cutoff", "class", "retained", "lower_tail_score", "status"))
        writer.writeheader()
        writer.writerows(details)
    print(f"Wrote {len(report['tracks'])} calibration tracks and {len(details):,} per-class cutoff rows")


if __name__ == "__main__":
    main()
