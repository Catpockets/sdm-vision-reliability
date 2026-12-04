"""Verify and summarize the published PathMNIST artifacts without checkpoints."""

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets" / "pathmnist"
MODES = ("compact_only", "standard_only", "sdm", "temperature")
BURST_DEADLINES_MS = (50, 100)


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, *fields):
    result = {tuple(row[field] for field in fields): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Repeated evidence key {fields}")
    return result


def require(check, message):
    if not check:
        raise ValueError(message)


def calibration(rows):
    shared = [r for r in rows if r["method"] == "sdm_identity"]
    local = [r for r in rows if r["method"] == "sdm_local_min10"]
    pairs = index(local, "train_per_class", "train_seed", "calibration_seed", "track", "origin")
    shifts = [int(row["admitted"]) - int(pairs[key[:-1] + ("source",)]["admitted"])
              for key, row in pairs.items() if key[-1] == "target"]
    require(len(local) == len(shared) == 72 and len(shifts) == 36, "Unexpected calibration matrix")
    require(all(0 <= int(r["correct_admitted"]) <= int(r["admitted"]) <= int(r["examples"])
                and int(r["examples"]) == 6505 for r in local + shared), "Invalid calibration counts")
    active = [r for r in local if int(r["admitted"]) > 0]
    return {
        "local_fits": len(local),
        "nonempty_local_fits": len(active),
        "local_fits_at_95_percent": sum(100 * int(r["correct_admitted"]) >= 95 * int(r["admitted"]) for r in active),
        "nonempty_shared_fits": sum(int(r["admitted"]) > 0 for r in shared),
        "target_increased": sum(value > 0 for value in shifts),
        "target_decreased": sum(value < 0 for value in shifts),
    }


def cascades(rows):
    by_policy = index(rows, "primary_seed", "fallback_seed", "origin", "calibration_seed", "track", "method")
    require(len(rows) == 342, "Unexpected cascade matrix")
    pairs = sorted({key[:2] for key in by_policy})
    models = []
    for a, b in pairs:
        compact = by_policy[a, b, "", "", "", "compact_only"]
        standard = by_policy[a, b, "", "", "", "standard_only"]
        if a == b:
            models.append({"seed": int(a), "examples": int(compact["examples"]),
                           "compact_correct": int(compact["correct"]), "standard_correct": int(standard["correct"])})
    decisions, matched = [], []
    for key, row in by_policy.items():
        compact = by_policy[key[:2] + ("", "", "", "compact_only")]
        standard = by_policy[key[:2] + ("", "", "", "standard_only")]
        n, accepted, fallback, correct, gain, loss = (int(row[field]) for field in (
            "examples", "compact_accepted", "fallback_calls", "correct",
            "gains_vs_fallback_only", "losses_vs_fallback_only",
        ))
        require(accepted + fallback == n and 0 <= correct <= n and n == 6505,
                f"Invalid cascade counts for {key}")
        require(correct == int(standard["correct"]) + gain - loss
                and correct - int(compact["correct"]) == int(row["net_correct_vs_compact_only"]),
                f"Unreconciled accuracy for {key}")
        if key[-1] == "sdm_local_min10":
            control = by_policy[key[:-1] + ("temperature_retrospective_min10",)]
            require(int(control["class_budget_l1_vs_sdm"]) == 0 and int(control["fallback_calls"]) == fallback,
                    f"Temperature match drifted for {key}")
            matched.append(correct - int(control["correct"]))
            decisions.append({"same_seed": key[0] == key[1], "examples": n,
                              "standard_calls_skipped": accepted,
                              "net_correct_vs_compact": correct - int(compact["correct"])})
    require(len(models) == 3 and len(matched) == 108, "Unexpected cascade coverage")
    return {
        "same_seed_models": models,
        "same_seed_sdm": [row for row in decisions if row["same_seed"]],
        "all_pair_count": len(decisions),
        "sdm_beats_compact": sum(r["net_correct_vs_compact"] > 0 for r in decisions),
        "sdm_vs_matched_temperature": {
            "wins": sum(delta > 0 for delta in matched), "ties": matched.count(0),
            "losses": sum(delta < 0 for delta in matched),
        },
    }


def compare_with_receipt(receipt, measured):
    for key, value in measured.items():
        require(np.isclose(receipt[key], value, rtol=1e-12, atol=1e-12), f"Timing receipt disagrees at {key}")


def single_request(raw, receipt):
    grouped = defaultdict(list)
    index(raw, "repeat", "dataset_index", "mode")
    for row in raw:
        grouped[row["mode"]].append(row)
    require(set(grouped) == set(MODES), "Unexpected single-request mode")
    paired = None
    for mode, rows in grouped.items():
        keys = {(r["repeat"], r["dataset_index"]) for r in rows}
        paired = keys if paired is None else paired
        require(keys == paired and len(keys) == receipt["n_patches"] * receipt["repeats"],
                "Single-request populations differ")
        timing = np.array([int(r["latency_ns"]) for r in rows]) / 1e6
        require((timing > 0).all(), "Invalid single-request duration")
        compare_with_receipt(receipt["modes"][mode], {
            "mean_ms": timing.mean(), "p50_ms": np.median(timing), "p95_ms": np.quantile(timing, .95),
            "n": len(timing), "standard_calls": sum(r["standard_called"] == "True" for r in rows),
        })
    return receipt["modes"]


def queued(raw, receipt):
    fields = ("rate", "batch_cap", "mode", "repeat")
    dimensions = (receipt["rates"], (1, 8), MODES, range(1, receipt["repeats"] + 1))
    bursty = "burst_sizes" in receipt
    if bursty:
        require(receipt["burst_peak_multiplier"] >= 1 and all(
            size > 0 and receipt["n_patches"] % size == 0 for size in receipt["burst_sizes"]
        ), "Invalid burst geometry")
        fields += ("burst_size",)
        dimensions += (receipt["burst_sizes"],)
    index(raw, *fields, "position")
    streams = {tuple(str(row[field]) for field in fields): row for row in receipt["streams"]}
    require(len(streams) == len(receipt["streams"]), "Repeated queued stream")
    require(set(streams) == {tuple(map(str, key)) for key in product(*dimensions)},
            "Incomplete queued stream matrix")
    groups = defaultdict(list)
    for row in raw:
        groups[tuple(row[field] for field in fields)].append(row)
    require(set(groups) == streams.keys(), "Queued populations differ")
    same_mode_outcomes = {}
    cohort = None
    verified = []
    for key, members in groups.items():
        positions = [int(r["position"]) for r in members]
        require(positions == list(range(receipt["n_patches"])), f"Queue order changed for {key}")
        ids = [r["dataset_index"] for r in members]
        cohort = ids if cohort is None else cohort
        require(ids == cohort, f"Patch order changed for {key}")
        planned, arrival, start, end, busy, fill = (
            np.array([int(r[field]) for r in members])
            for field in ("planned_ns", "arrival_ns", "start_ns", "done_ns", "busy_ns", "fill_ns")
        )
        require((planned >= 0).all() and (planned <= arrival).all() and (arrival <= start).all()
                and (start <= end).all() and (busy >= 0).all() and (fill >= 0).all()
                and (start - arrival == busy + fill).all(), f"Invalid queue timing for {key}")
        outcomes = [(r["prediction"], r["standard_called"]) for r in members]
        require(outcomes == same_mode_outcomes.setdefault(key[2], outcomes), f"Route or prediction changed for {key}")
        if bursty:
            burst_size = int(key[-1])
            cycles, within = np.divmod(positions, burst_size)
            expected = np.rint((cycles * burst_size + within / receipt["burst_peak_multiplier"]) * (1e9 / int(key[0])))
            require(np.array_equal(planned, expected), f"Unexpected planned burst schedule for {key}")
        compare_with_receipt(streams[key], {
            "p95_ms": np.quantile(end - arrival, .95) / 1e6,
            "p95_from_planned_ms": np.quantile(end - planned, .95) / 1e6,
            "p95_fill_ms": np.quantile(fill, .95) / 1e6, "p95_busy_ms": np.quantile(busy, .95) / 1e6,
            "standard_calls": sum(r["standard_called"] == "True" for r in members),
        })
        summary = {field: streams[key][field] for field in (*fields, "p95_ms", "p95_fill_ms", "p95_busy_ms", "standard_calls")}
        if bursty:
            summary["completed_by_ms"] = {
                str(deadline): int(np.count_nonzero(end - planned <= deadline * 1_000_000))
                for deadline in BURST_DEADLINES_MS
            }
        verified.append(summary)
    return sorted(verified, key=lambda row: tuple(row[field] for field in fields))


def collect(root):
    sources = {}

    def take(name, reader):
        path = root / name
        with path.open("rb") as stream:
            sources[name] = file_digest(stream, "sha256").hexdigest()
        return reader(path)

    def read_json(path):
        return json.loads(path.read_text())

    evidence = {
        "calibration": calibration(take("backbone-sensitivity.csv", read_rows)),
        "cascade": cascades(take("compact-cascade.csv", read_rows)),
        "single_request": {
            device: single_request(take(f"live-single-{device}.csv.gz", read_rows),
                                   take(f"live-single-{device}.json", read_json))
            for device in ("mps", "cpu")
        },
        "batch_fill": queued(take("batch-fill-mps.csv.gz", read_rows), take("batch-fill-mps.json", read_json)),
    }
    burst_csv, burst_json = "burst-fill-mps.csv.gz", "burst-fill-mps.json"
    if (root / burst_csv).exists() or (root / burst_json).exists():
        burst_receipt = take(burst_json, read_json)
        evidence["burst_fill"] = {"n_patches": burst_receipt["n_patches"],
                                  "streams": queued(take(burst_csv, read_rows), burst_receipt)}
    evidence["sources"] = sources
    return evidence


def plot(data, output):
    import matplotlib.pyplot as plt

    colors = ("#08685A", "#42628B", "#963B2D", "#9B671C")
    names = ("Compact only", "Standard only", "SDM cascade", "Temperature cascade")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    models = data["cascade"]["same_seed_models"]
    seed = np.arange(len(models))
    accuracy = {model: [100 * row[f"{model}_correct"] / row["examples"] for row in models]
                for model in ("compact", "standard")}
    axes[0].vlines(seed, accuracy["standard"], accuracy["compact"], color="#9CA8B3", lw=1.5)
    for i, model in enumerate(("compact", "standard")):
        axes[0].scatter(seed, accuracy[model], color=colors[i], marker=("o", "s")[i], s=42)
    axes[0].set_xticks(seed, [row["seed"] for row in models])
    axes[0].set(xlabel="Training seed", ylabel="Held-out accuracy (%)", title="A. Standalone accuracy", ylim=(74, 81))

    device_ids = np.arange(2)
    for i, mode in enumerate(MODES):
        timing = [data["single_request"][device][mode]["p95_ms"] for device in ("mps", "cpu")]
        axes[1].bar(device_ids + (i - 1.5) * .19, timing, width=.17, color=colors[i])
    axes[1].set_xticks(device_ids, ("MPS", "CPU"))
    axes[1].set(ylabel="p95 latency (ms)", title="B. Single request", ylim=(0, 10))

    rates = (60, 240, 750)
    keys = index(data["batch_fill"], "rate", "batch_cap", "mode", "repeat")
    for i, mode in enumerate(MODES):
        for repeat, marker in ((1, "o"), (2, "D")):
            timing = [keys[rate, 8, mode, repeat]["p95_ms"] for rate in rates]
            axes[2].scatter(np.arange(3) + (i - 1.5) * .16, timing, s=24, color=colors[i],
                            alpha=1 if repeat == 1 else .7, marker=marker)
    axes[2].set_xticks(range(3), rates)
    axes[2].set(xlabel="Arrivals per second", ylabel="p95 latency (ms)", title="C. Up to eight per batch", ylim=(0, 49))

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=color, lw=3, label=name) for color, name in zip(colors, names, strict=True)]
    fig.legend(handles=handles, ncols=4, loc="outside lower center", frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E5E8EC")
        ax.set_axisbelow(True)
        ax.title.set_fontweight("bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    evidence = collect(args.assets)
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    if args.plot:
        plot(evidence, args.plot)


if __name__ == "__main__":
    main()
