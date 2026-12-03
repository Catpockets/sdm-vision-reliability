"""Build manuscript aggregates from the verified CIFAR-100 follow-up receipts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

TRACKS = {"standard": 25, "enlarged": 100}
RUNS = ("main", "short_repeat", "high_load_repeat")
ROUTES = ("convnext_immediate", "convnext", "temperature", "sdm_cached")


def index_rows(rows, *fields):
    indexed = {tuple(row[field] for field in fields): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate evidence rows")
    return indexed


def read_receipt(path, name, sources):
    content = path.read_bytes()
    sources[name] = {"file": path.name, "sha256": sha256(content).hexdigest()}
    return json.loads(content)


def collect(args):
    sources = {}
    subsets = read_receipt(args.subsets, "subset", sources)
    cascade = read_receipt(args.cascade, "cascade", sources)
    prefilled = read_receipt(args.prefilled, "prefilled", sources)
    queues = {run: read_receipt(path, run, sources) for run, path in zip(RUNS, args.queues, strict=True)}
    if (subsets["training_candidate"] != cascade["primary_revision"]
            or subsets["source_plan_sha256"] != cascade["primary_plan_sha256"]):
        raise ValueError("Subset and cascade results use different training runs")
    if prefilled["input_routing_sha256"] != sources["cascade"]["sha256"]:
        raise ValueError("Prefilled latency uses a different cascade receipt")
    subset_rows = index_rows(subsets["rows"], "draw", "track", "method")
    routing_rows = index_rows(cascade["rows"], "draw", "calibration_track", "policy")
    selective, routing = [], []
    for draw in range(1, 6):
        for track, budget in TRACKS.items():
            for method in ("temperature", "sdm_identity"):
                row = subset_rows[draw, track, method]
                total, admitted, correct = row["examples"], row["admitted"], row["correct_admitted"]
                if not 0 <= correct <= admitted <= total or total <= 0:
                    raise ValueError("Invalid selective counts")
                if (row["coverage"] != admitted / total
                        or row["accepted_accuracy"] != (correct / admitted if admitted else None)):
                    raise ValueError("Selective rates do not reconcile")
                selective.append({"draw": draw, "calibration_per_class": budget, "method": method,
                                  "eligible": total, "admitted": admitted, "correct": correct,
                                  "coverage": row["coverage"], "precision": row["accepted_accuracy"]})

            sdm = routing_rows[draw, track, "sdm"]
            for design in ("matched_budget", "frozen_budget"):
                temp = routing_rows[draw, track, f"temperature_{design}"]
                total = sdm["examples"]
                if total != temp["examples"] or total < 1:
                    raise ValueError("Cascade test populations differ")
                if design == "matched_budget" and sdm["fallback_calls"] != temp["fallback_calls"]:
                    raise ValueError("Reported matched fallback budgets differ")
                routing.append({
                    "draw": draw, "calibration_per_class": budget, "design": design, "eligible": total,
                    "sdm_correct": sdm["correct"], "temperature_correct": temp["correct"],
                    "sdm_fallback": sdm["fallback_calls"], "temperature_fallback": temp["fallback_calls"],
                })

    latency_rows = index_rows(prefilled["summary"], "draw", "batch_size", "policy")
    timing = []
    for size in (1, 2, 4, 8, 16, 32):
        for method in ROUTES[1:]:
            row = latency_rows[0, size, method]
            if row["prediction_disagreements"] or row["routing_disagreements"]:
                raise ValueError("Prefilled latency and audited replay disagree")
            timing.append({key: row[key] for key in (
                "batch_size", "policy", "p50_ms", "p95_ms", "images_per_second",
            )})

    queue_results = []
    for name, receipt in queues.items():
        if (receipt["input_routing_sha256"] != sources["cascade"]["sha256"]
                or receipt["host_cpu"] != prefilled["host_cpu"] or receipt["device"] != prefilled["device"]
                or receipt["source_revision"] != queues["main"]["source_revision"]):
            raise ValueError("Queue and prefilled evidence use different routing inputs or device")
        for row in receipt["summary"]:
            if row["prediction_disagreements"] or row["routing_disagreements"]:
                raise ValueError("Queue predictions and audited replay disagree")
            queue_results.append({"run": name, **{key: row[key] for key in (
                "rate", "policy", "timeout_ms", "requests", "p50_ms", "p95_ms", "p95_queue_ms",
            )}})

    return {
        "scope": "Exploratory clean CIFAR-100 subset and local serving comparisons.",
        "sources": sources,
        "subset_training_revision": subsets["training_candidate"],
        "subset_screening_revision": subsets["screening_candidate"],
        "prefilled_revision": prefilled["source_revision"],
        "streaming_revision": queues["main"]["source_revision"],
        "device": {"host": prefilled["host_cpu"], "accelerator": prefilled["device"],
                   "torch": prefilled["torch"], "platform": prefilled["platform"]},
        "selective_prediction": selective, "cascade": routing, "prefilled": timing, "streams": queue_results,
    }


def plot(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (accuracy, routing) = plt.subplots(1, 2, figsize=(10, 4.0), layout="constrained")
    for method, name, color, marker in (
        ("temperature", "Temperature softmax", "#1767a1", "s"),
        ("sdm_identity", "Identity SDM", "#117859", "D"),
    ):
        rows = [r for r in data["selective_prediction"]
                if r["calibration_per_class"] == 100 and r["method"] == method and r["precision"] is not None]
        accuracy.scatter([r["coverage"] for r in rows], [r["precision"] for r in rows],
                         label=name, marker=marker, color=color, s=46, zorder=3)
    accuracy.axhline(.95, color="#565969", linestyle="--", linewidth=1, label="95% target")
    accuracy.set(title="Selective prediction at 100 images per class", xlabel="Coverage",
                 ylabel="Precision among admissions", xlim=(0, 1), ylim=(.91, 1.012))
    accuracy.xaxis.set_major_formatter(PercentFormatter(1))
    accuracy.yaxis.set_major_formatter(PercentFormatter(1))
    accuracy.legend(frameon=False, loc="lower left", fontsize=9)

    for budget, offset, color in ((25, -.16, "#1767a1"), (100, .16, "#ae4d16")):
        rows = [r for r in data["cascade"] if r["design"] == "matched_budget" and r["calibration_per_class"] == budget]
        routing.scatter([r["draw"] + offset for r in rows],
                        [r["temperature_correct"] - r["sdm_correct"] for r in rows],
                        color=color, marker="o" if budget == 25 else "s", s=43, label=f"{budget} images per class", zorder=3)
    routing.axhline(0, color="#565969", linewidth=1)
    routing.set(title="Cascade at the same fallback budget", xlabel="CIFAR-100 class draw",
                ylabel="Additional correct predictions with temperature", xticks=range(1, 6),
                yticks=range(5), ylim=(-.45, 4.5))
    routing.legend(frameon=False, loc="upper right", fontsize=9)
    for axis in (accuracy, routing):
        axis.grid(axis="y", alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("subsets", "cascade", "prefilled", "output", "figure"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--queues", required=True, nargs=3, type=Path, metavar=("MAIN", "SHORT", "HIGH"))
    args = parser.parse_args()
    data = collect(args)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    plot(data, args.figure)


if __name__ == "__main__":
    main()
