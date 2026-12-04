# NVIDIA dataset campaign

The [campaign notebook](../notebooks/05_nvidia_dataset_campaign.ipynb) previews
and launches the independent ConvNeXt benchmarks from
[notebook 04](../notebooks/04_cifar100_sdm_calibration_comparison.ipynb) and
[notebooks 14–19](dataset-reliability-notebooks.md). The runner uses seed 42,
20 epochs and batch size 128. It uses the existing notebooks' validation-only
checkpoint selection, nested calibration sets, and official test evaluation.

| Dataset or role | Campaign status |
|---|---|
| CIFAR-100, CIFAR-10, MNIST, Fashion-MNIST, KMNIST, EMNIST Balanced, SVHN | These seven in-distribution classifiers run through the campaign. CIFAR-100 uses its existing notebook 04 driver. |
| CIFAR-100-C, SVHN far-OOD | Evaluation inputs for frozen CIFAR-100 models. See the [shift protocol](matched-shift-evaluation.md). |
| Imagenette | Teammate experiments in notebooks 08–10 remain a separate workflow. |
| PathMNIST | Separate triage experiment with a different split and backbone protocol. |
| Annotation overlays, additional external datasets, anomaly and VLM tasks such as POPE | Require their own inputs and evaluation protocol. They have no classifier job in this runner. |

## Prepare and preview

Use Python 3.12, install `requirements-training.txt`, and install a matching
CUDA-enabled PyTorch and torchvision pair using the
[official PyTorch selector](https://pytorch.org/get-started/locally/). Prepare
the digit and image archives and pretrained weights described in the notebook
guide. The runner reads `<data-root>/datasets/<dataset>` for notebooks 14–19,
`<data-root>/cifar100/cifar-100-python/` for notebook 04, and the torchvision
ConvNeXt-Tiny weights in the Torch Hub cache. Planning checks development data
and verifies the cached weights against the SHA-256 prefix published by
torchvision. It checks the SVHN test archive checksum and the presence
of EMNIST Balanced test files because those training loaders can succeed
without their held-out inputs. Planning does not load official test images
or labels. Each notebook evaluates the test split after freezing calibration.

```bash
python scripts/run_nvidia_campaign.py --data-root /path/to/cache
```

Repeat `--dataset` to select a subset. Planning prints readiness to stdout and
leaves the output directory untouched.

## Verify CUDA checkpoint resume

On the NVIDIA host, run this offline check before starting the full campaign.
Give it a fresh output directory so an earlier checkpoint cannot satisfy the check.

```bash
python scripts/run_dataset_notebook.py --dataset mnist --check-cuda-resume \
  --data-root /path/to/cache --output-root /path/outside/git/mnist-cuda-resume
```

The first process trains one short epoch and stops after saving both checkpoints.
A second process restores epoch 1, trains epoch 2 and finishes the smoke evaluation.
The driver checks both logs and the final checkpoint for a completed two-epoch CUDA
run. Keep `pause.log`, `resume.log` and the checkpoint from that directory as evidence.
The smoke uses small subsets and produces no campaign retention decision.
Both smoke processes require NVIDIA CUDA before executing any notebook code.

## Execute and monitor

```bash
python scripts/run_nvidia_campaign.py --data-root /path/to/cache \
  --output-root /path/outside/git/nvidia-runs --execute
```

The command prints the individual log paths and updates `campaign-status.json`
after each state change. Check a live job with `tail -f /path/outside/git/nvidia-runs/mnist.log`.
Run the same command with the same output root to resume from the last valid
epoch checkpoint. You can use `--dataset svhn` to retry just SVHN. The shared
status file preserves other datasets' recorded outcomes and marks a previous
running job as interrupted after the new invocation acquires the writer lock.
The printed report and exit code cover the selected datasets.

On Linux and macOS, a running notebook keeps the output directory locked
even if the launcher exits abruptly. A retry with the same output directory
can start after the notebook process exits. The launcher also honors the
SQLite lock used by older versions of the runner.

Every successful notebook job is audited against its full official test
population and completed CUDA checkpoint. The report labels it `retained`
when at least 90% of test predictions are correct and `below_target` otherwise.
Both outcomes keep their checkpoint, split manifest, logits, embeddings and
results outside Git. Accuracy decides which completed outputs are retained for
this campaign and is never used to choose a checkpoint, fit a temperature, or
select a decision threshold. Missing data, failed jobs and absent CUDA have
separate statuses or exit errors.

For notebooks 14–19, the campaign also requires CUDA inside each notebook
process. If CUDA is unavailable when a worker starts, it exits before loading
data or writing a checkpoint.

CIFAR-100 writes its own driver receipt and separate standard and enlarged
calibration archives. The campaign verifies the receipt's notebook and driver
hashes, the complete epoch history, the official split indices, and the nested
calibration arrays before applying the same retention rule.
