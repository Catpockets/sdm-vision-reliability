"""Prepare and run the notebook 14–19 ConvNeXt benchmarks on NVIDIA CUDA."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile

import torch
from torchvision.models import ConvNeXt_Tiny_Weights

from audit_id_one_epoch import audit
from benchmark_datasets import DATASETS, load_dataset
from build_dataset_notebooks import ROOT

EPOCHS = 20
BATCH_SIZE = 128
MIN_TOP1_PERCENT = 90
RUN_SUFFIX = Path("convnext_tiny_imagenet1k_v1/seed_42/calibration_25_vs_100/benchmark")


def cuda_available():
    return torch.version.cuda is not None and torch.cuda.is_available()


def prepare(dataset_names, data_root):
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    weight_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    jobs = []
    for name in dataset_names:
        try:
            development = load_dataset(DATASETS[name], data_root / "datasets", train=True,
                                       transform=None, download=False)
        except (RuntimeError, OSError, ValueError, EOFError) as error:
            jobs.append({"dataset": name, "status": "needs_data", "reason": str(error)})
            continue
        jobs.append({"dataset": name, "status": "prepared" if weight_path.is_file() else "needs_weights",
                     "development_examples": len(development)})
        del development
    has_cuda = cuda_available()
    return {"cuda_available": has_cuda, "cuda_device": torch.cuda.get_device_name(0) if has_cuda else None,
            "pytorch_cuda_version": torch.version.cuda, "pretrained_weights": str(weight_path),
            "pretrained_weights_present": weight_path.is_file(), "epochs": EPOCHS,
            "minimum_top1_percent": MIN_TOP1_PERCENT, "jobs": jobs}


def write_status(path, report):
    with NamedTemporaryFile(mode="w", suffix=".json", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def audit_result(dataset, run_dir, data_root):
    metadata = json.loads((run_dir / "experiment_metadata_full.json").read_text())
    config = metadata["config"]
    if config["device"] != "cuda" or config["epochs"] != EPOCHS or config["batch_size"] != BATCH_SIZE:
        raise ValueError("Expected a CUDA benchmark with the campaign epoch and batch settings")
    result = audit(run_dir, data_root / "datasets", dataset, epochs=EPOCHS)
    correct = result["test_correct"]
    count = result["splits"]["test"]
    return {"status": "retained" if correct * 100 >= count * MIN_TOP1_PERCENT else "below_target",
            "test_correct": correct, "test_count": count, "test_accuracy": correct / count,
            "artifacts_sha256": result["artifacts"]}


def run_jobs(report, data_root, output_root):
    """Use the existing notebook checkpoint and audit paths for each dataset."""
    status_file = output_root / "campaign-status.json"
    environment = {**os.environ, "SDM_EPOCHS": str(EPOCHS), "SDM_BATCH_SIZE": str(BATCH_SIZE), "SDM_FORCE_RETRAIN": "0"}
    write_status(status_file, report)
    for job in report["jobs"]:
        if job["status"] != "prepared":
            continue
        dataset = job["dataset"]
        log = output_root / f"{dataset}.log"
        run_dir = output_root / dataset / RUN_SUFFIX
        command = [sys.executable, "-u", str(ROOT / "scripts/run_dataset_notebook.py"), "--dataset", dataset,
                   "--mode", "benchmark", "--offline", "--data-root", str(data_root), "--output-root", str(output_root)]
        job.update(status="running", log=str(log), run_directory=str(run_dir))
        write_status(status_file, report)
        print(f"Running {dataset}. Progress is written to {log}", flush=True)
        try:
            with log.open("ab") as stream:
                subprocess.run(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            job.update(audit_result(dataset, run_dir, data_root))
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            job.update(status="failed", reason=str(error))
        write_status(status_file, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dataset", action="append", choices=tuple(DATASETS), help="Choose a dataset. Repeat to select more.")
    parser.add_argument("--execute", action="store_true", help="Run prepared jobs on CUDA. The default prints a plan only.")
    args = parser.parse_args()
    if args.execute and (args.output_root is None or not cuda_available()):
        parser.error("Execution requires --output-root and an available NVIDIA CUDA device.")
    data_root = args.data_root.expanduser().resolve()
    names = list(dict.fromkeys(args.dataset or DATASETS))
    report = prepare(names, data_root)
    if args.execute:
        output_root = args.output_root.expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        # SQLite releases the writer lock if execution stops abruptly, so the same root can resume.
        with closing(sqlite3.connect(output_root / ".campaign-lock.sqlite3", timeout=0)) as lock:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as error:
                parser.error(f"Could not lock campaign output root: {error}")
            run_jobs(report, data_root, output_root)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.execute and any(job["status"] not in {"retained", "below_target"} for job in report["jobs"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
