"""Prepare and run the CIFAR-100 and notebook 14–19 benchmarks on NVIDIA CUDA."""

import argparse
from contextlib import ExitStack, closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torchvision.datasets import CIFAR100, SVHN
from torchvision.datasets.utils import check_integrity
from torchvision.models import ConvNeXt_Tiny_Weights

from audit_id_one_epoch import audit, checkpoint_policy, read_csv, verify_close, verify_splits
from benchmark_datasets import DATASETS, load_dataset
from build_dataset_notebooks import ROOT
from shift_metrics import fingerprint

EPOCHS = 20
BATCH_SIZE = 128
MIN_TOP1_PERCENT = 90
RUN_SUFFIX = Path("convnext_tiny_imagenet1k_v1/seed_42/calibration_25_vs_100/benchmark")
CIFAR100_RUN_SUFFIX = Path("cifar100_convnext/seed_42/benchmark")
CAMPAIGN_DATASETS = ("cifar100", *DATASETS)


def cuda_available():
    return torch.version.cuda is not None and torch.cuda.is_available()


def open_development(name, data_root):
    if name == "cifar100":
        return CIFAR100(data_root / "cifar100", train=True, download=False)
    return load_dataset(DATASETS[name], data_root / "datasets", train=True, transform=None, download=False)


def check_held_out_inputs(name, development, data_root):
    # CIFAR and the other MNIST loaders already check for both splits when opening training data.
    if name == "svhn":
        _, filename, checksum = SVHN.split_list["test"]
        path = data_root / "datasets" / "svhn" / filename
        if not check_integrity(path, checksum):
            raise ValueError(f"Official SVHN test archive is missing or has an invalid checksum: {path}")
    if name == "emnist_balanced":
        processed = Path(development.processed_folder)
        if (processed / development.training_file).is_file() and (processed / development.test_file).is_file():
            return
        for resource in ("images-idx3-ubyte", "labels-idx1-ubyte"):
            path = Path(development.raw_folder) / f"emnist-{development.split}-test-{resource}"
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Official EMNIST test file is missing or empty: {path}")


def prepare(dataset_names, data_root):
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    weight_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    weights_present = weight_path.is_file()
    weight_checksum = weight_path.stem.rsplit("-", 1)[-1]
    weights_verified = weights_present and fingerprint(weight_path).startswith(weight_checksum)
    jobs = []
    for name in dataset_names:
        try:
            development = open_development(name, data_root)
        except (RuntimeError, OSError, ValueError, EOFError) as error:
            jobs.append({"dataset": name, "status": "needs_data", "reason": str(error)})
            continue
        development_examples = len(development)
        try:
            check_held_out_inputs(name, development, data_root)
        except (OSError, ValueError) as error:
            jobs.append({"dataset": name, "status": "needs_test_data", "reason": str(error)})
            continue
        finally:
            del development
        job = {"dataset": name, "status": "prepared", "development_examples": development_examples}
        if not weights_verified:
            job.update(status="needs_weights", reason="Cached weights are missing or have an invalid checksum")
        jobs.append(job)
    has_cuda = cuda_available()
    return {"cuda_available": has_cuda, "cuda_device": torch.cuda.get_device_name(0) if has_cuda else None,
            "pytorch_cuda_version": torch.version.cuda, "pretrained_weights": str(weight_path),
            "pretrained_weights_present": weights_present, "pretrained_weights_verified": weights_verified,
            "epochs": EPOCHS, "minimum_top1_percent": MIN_TOP1_PERCENT, "jobs": jobs}


def write_status(path, report):
    with NamedTemporaryFile(mode="w", suffix=".json", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def campaign_lock(output_root):
    # Keep honoring the SQLite lock so existing launchers exclude a new run.
    with closing(sqlite3.connect(output_root / '.campaign-lock.sqlite3', timeout=0)) as legacy_lock:
        legacy_lock.execute('BEGIN IMMEDIATE')
        if os.name != 'posix':
            yield ()
            return

        import fcntl

        # Closing the launcher descriptor leaves the lock held by the notebook child.
        # Avoid explicitly unlocking the shared file description or unlinking its path.
        with (output_root / '.campaign.lock').open('ab') as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield (lease.fileno(),)


def audit_cifar100_exports(run_dir, data_root):
    train = np.asarray(open_development("cifar100", data_root).targets)
    labels = np.asarray(CIFAR100(data_root / "cifar100", train=False, download=False).targets)
    if (len(train), len(labels)) != (50_000, 10_000):
        raise ValueError("Unexpected CIFAR-100 development or test population")
    with np.load(run_dir / "split_indices.npz", allow_pickle=False) as saved:
        splits = dict(saved)
    verify_splits(splits, train, classes=100)
    for name, ids, targets in (("reference_outputs.npz", splits["train"], train[splits["train"]]),
                               ("test_outputs.npz", np.arange(len(labels)), labels)):
        with np.load(run_dir / name, allow_pickle=False) as saved:
            checkpoint_policy(saved, ids, targets, name, classes=100, embeddings=True)
            if name == "test_outputs.npz":
                correct = int((saved["predictions"] == labels).sum())
    with np.load(run_dir / "calibration_enlarged_outputs.npz", allow_pickle=False) as enlarged, \
            np.load(run_dir / "calibration_standard_outputs.npz", allow_pickle=False) as standard:
        ids = splits["enlarged"]
        checkpoint_policy(enlarged, ids, train[ids], "CIFAR-100 calibration", classes=100, embeddings=True)
        keep = np.isin(ids, splits["standard"])
        for key in ("logits", "probabilities", "embeddings", "targets", "predictions"):
            if not np.array_equal(standard[key], enlarged[key][keep]):
                raise ValueError(f"CIFAR-100 standard calibration disagrees at {key}")
    scores = read_csv(run_dir / "test_reliability_metrics_full.csv")
    raw, = (row for row in scores if row["method"] == "softmax")
    verify_close(correct / len(labels), float(raw["accuracy"]), "CIFAR-100 top-1")
    return correct, len(labels)


def audit_cifar100_run(run_dir, data_root, config):
    execution = json.loads((run_dir / "cifar100_execution.json").read_text())
    if (execution["kind"], execution["mode"], execution["status"]) != (
            "cifar100", "benchmark", "completed_full_run"):
        raise ValueError("Expected a completed CIFAR-100 execution receipt")
    if (execution["source_notebook_sha256"] != fingerprint(ROOT / "notebooks/04_cifar100_sdm_calibration_comparison.ipynb")
            or execution["execution_driver_sha256"] != fingerprint(ROOT / "scripts/run_cifar_notebook.py")):
        raise ValueError("CIFAR-100 execution receipt belongs to different source code")
    checkpoint = torch.load(run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    if (checkpoint["config"] != config or not checkpoint["training_complete"]
            or checkpoint["completed_epochs"] != EPOCHS
            or [row["epoch"] for row in checkpoint["history"]] != list(range(1, EPOCHS + 1))):
        raise ValueError("Expected a completed CIFAR-100 checkpoint with full epoch history")
    correct, count = audit_cifar100_exports(run_dir, data_root)
    names = ("best_checkpoint.pt", "split_indices.npz", "cifar100_execution.json", "experiment_metadata_full.json",
             "reference_outputs.npz", "calibration_enlarged_outputs.npz", "calibration_standard_outputs.npz",
             "test_outputs.npz", "test_reliability_metrics_full.csv")
    return {"test_correct": correct, "splits": {"test": count},
            "artifacts": {name: fingerprint(run_dir / name) for name in names}}


def audit_result(dataset, run_dir, data_root):
    metadata = json.loads((run_dir / "experiment_metadata_full.json").read_text())
    config = metadata["config"]
    if config["device"] != "cuda" or config["epochs"] != EPOCHS or config["batch_size"] != BATCH_SIZE:
        raise ValueError("Expected a CUDA benchmark with the campaign epoch and batch settings")
    if dataset == "cifar100":
        if (config["seed"], config["run_mode"]) != (42, "benchmark"):
            raise ValueError("Expected the seed-42 CIFAR-100 benchmark configuration")
        result = audit_cifar100_run(run_dir, data_root, config)
    else:
        result = audit(run_dir, data_root / "datasets", dataset, epochs=EPOCHS)
    correct = result["test_correct"]
    count = result["splits"]["test"]
    return {"status": "retained" if correct * 100 >= count * MIN_TOP1_PERCENT else "below_target",
            "test_correct": correct, "test_count": count, "test_accuracy": correct / count,
            "artifacts_sha256": result["artifacts"]}


def run_jobs(report, data_root, output_root, lock_fds=()):
    """Use the existing notebook checkpoint and audit paths for each dataset."""
    status_file = output_root / "campaign-status.json"
    try:
        previous_jobs = json.loads(status_file.read_text())["jobs"]
    except FileNotFoundError:
        previous_jobs = []
    selected = {job["dataset"] for job in report["jobs"]}
    all_jobs = list(report["jobs"])
    for job in previous_jobs:
        if job["dataset"] not in selected:
            # Acquiring the writer lock means no earlier run is still updating this status.
            all_jobs.append({**job, "status": "interrupted"} if job["status"] == "running" else job)
    saved_report = {**report, "jobs": all_jobs}
    environment = {**os.environ, "SDM_EPOCHS": str(EPOCHS), "SDM_BATCH_SIZE": str(BATCH_SIZE), "SDM_FORCE_RETRAIN": "0"}
    write_status(status_file, saved_report)
    for job in report["jobs"]:
        if job["status"] != "prepared":
            continue
        dataset = job["dataset"]
        log = output_root / f"{dataset}.log"
        if dataset == "cifar100":
            run_dir = output_root / CIFAR100_RUN_SUFFIX
            driver = [str(ROOT / "scripts/run_cifar_notebook.py"), "cifar100", "--device", "cuda"]
        else:
            run_dir = output_root / dataset / RUN_SUFFIX
            driver = [str(ROOT / "scripts/run_dataset_notebook.py"), "--dataset", dataset]
        command = [sys.executable, "-u", *driver, "--mode", "benchmark", "--offline",
                   "--data-root", str(data_root), "--output-root", str(output_root)]
        job.update(status="running", log=str(log), run_directory=str(run_dir))
        write_status(status_file, saved_report)
        print(f"Running {dataset}. Progress is written to {log}", flush=True)
        try:
            with log.open("ab") as stream:
                subprocess.run(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                               stdout=stream, stderr=subprocess.STDOUT, check=True, pass_fds=lock_fds)
            job.update(audit_result(dataset, run_dir, data_root))
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            job.update(status="failed", reason=str(error))
        write_status(status_file, saved_report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dataset", action="append", choices=CAMPAIGN_DATASETS,
                        help="Choose a dataset. Repeat to select more.")
    parser.add_argument("--execute", action="store_true", help="Run prepared jobs on CUDA. The default prints a plan only.")
    args = parser.parse_args()
    if args.execute and (args.output_root is None or not cuda_available()):
        parser.error("Execution requires --output-root and an available NVIDIA CUDA device.")
    data_root = args.data_root.expanduser().resolve()
    names = list(dict.fromkeys(args.dataset or CAMPAIGN_DATASETS))
    report = prepare(names, data_root)
    if args.execute:
        output_root = args.output_root.expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            try:
                lock_fds = stack.enter_context(campaign_lock(output_root))
            except (OSError, sqlite3.OperationalError) as error:
                parser.error(f"Could not lock campaign output root: {error}")
            run_jobs(report, data_root, output_root, lock_fds)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.execute and any(job["status"] not in {"retained", "below_target"} for job in report["jobs"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
