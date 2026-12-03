"""Audit the matched-coverage comparisons for the four archived 20-epoch runs."""

import argparse
import ast
import json
from pathlib import Path
import sys

from audit_id_one_epoch import audit
from shift_metrics import fingerprint

DATASETS = ("mnist", "fashion_mnist", "kmnist", "emnist_balanced")
MINIMUM_CLASS_SUPPORT = 20
RUN_SUFFIX = Path("convnext_tiny_imagenet1k_v1/seed_42/calibration_25_vs_100/benchmark")


def recorded_normalization(path):
    lines = [line for line in path.read_text().splitlines() if line.startswith("{'global_mean':")]
    if len(lines) != 1:
        raise ValueError(f"Expected one recorded embedding normalization in {path}")
    values = ast.literal_eval(lines[0])
    return values["global_mean"], values["global_sample_std"]


def report(campaign, data, verified_archive=None):
    expected = json.loads(verified_archive.read_text()) if verified_archive else None
    results, local = [], []
    for dataset in DATASETS:
        print(f"Replaying {dataset}", file=sys.stderr, flush=True)
        root = campaign / "runs" / "datasets" / dataset / RUN_SUFFIX
        stats = recorded_normalization(campaign / f"{dataset}-benchmark.log")
        result = audit(root, data, dataset, match_coverage=True, epochs=20, normalization=stats,
                       class_specific_support=MINIMUM_CLASS_SUPPORT if expected is not None else None)
        if expected is not None:
            local.append({"dataset": dataset, "tracks": result.pop("class_specific_selection")})
        results.append({**result, "recorded_embedding_mean": stats[0], "recorded_embedding_sample_std": stats[1]})
    if expected is None:
        return {"results": results}
    if expected != {"results": results}:
        raise ValueError("Source runs do not reproduce the published archived comparisons")
    return {
        "archived_matches_sha256": fingerprint(verified_archive),
        "minimum_class_calibration_support": MINIMUM_CLASS_SUPPORT,
        "results": local,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path, help="Campaign directory containing the runs and logs.")
    parser.add_argument("--data", required=True, type=Path, help="Directory containing the official dataset caches.")
    parser.add_argument("--verified-archive", type=Path,
                        help="Reconcile this published archive and report class-specific selection.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = report(args.campaign, args.data, args.verified_archive)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
