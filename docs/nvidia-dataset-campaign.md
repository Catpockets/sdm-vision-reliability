# NVIDIA dataset campaign

The [campaign notebook](../notebooks/05_nvidia_dataset_campaign.ipynb) previews
and launches the independent ConvNeXt benchmarks from
[notebooks 14–19](dataset-reliability-notebooks.md). The runner uses seed 42,
20 epochs and batch size 128. It uses the existing notebooks' validation-only
checkpoint selection, nested calibration sets, and official test evaluation.

| Dataset or role | Campaign status |
|---|---|
| CIFAR-10, MNIST, Fashion-MNIST, KMNIST, EMNIST Balanced, SVHN | These six in-distribution classifiers run through the campaign. |
| CIFAR-100 | Separate existing ConvNeXt driver, `scripts/run_cifar_notebook.py cifar100`. |
| CIFAR-100-C, SVHN far-OOD | Evaluation inputs for frozen CIFAR-100 models. See the [shift protocol](matched-shift-evaluation.md). |
| Imagenette | Teammate experiments in notebooks 08–10 remain a separate workflow. |
| PathMNIST | Separate triage experiment with a different split and backbone protocol. |
| Annotation overlays, additional external datasets, anomaly and VLM tasks such as POPE | Require their own inputs and evaluation protocol. They have no classifier job in this runner. |

## Prepare and preview

Use Python 3.12, install `requirements-training.txt`, and install a matching
CUDA-enabled PyTorch and torchvision pair using the
[official PyTorch selector](https://pytorch.org/get-started/locally/). Prepare
the digit and image archives and pretrained weights described in the notebook
guide. The runner reads `<data-root>/datasets/<dataset>` and the torchvision
ConvNeXt-Tiny weights in the Torch Hub cache. Planning checks development data
and the weights file. The official test split is evaluated by each notebook
after it freezes its calibration choices.

```bash
python scripts/run_nvidia_campaign.py --data-root /path/to/cache
```

Repeat `--dataset` to select a subset. Planning prints readiness to stdout and
leaves the output directory untouched.

## Execute and monitor

```bash
python scripts/run_nvidia_campaign.py --data-root /path/to/cache \
  --output-root /path/outside/git/nvidia-runs --execute
```

The command prints the individual log paths and updates `campaign-status.json`
after each state change. Check a live job with `tail -f /path/outside/git/nvidia-runs/mnist.log`.
Run the same command with the same output root to resume from the last valid
epoch checkpoint. The campaign holds a single-writer lock for that root.

Every successful notebook job is audited against its full official test
population and completed CUDA checkpoint. The report labels it `retained`
when at least 90% of test predictions are correct and `below_target` otherwise.
Both outcomes keep their checkpoint, split manifest, logits, embeddings and
results outside Git. Accuracy decides which completed outputs are retained for
this campaign and is never used to choose a checkpoint, fit a temperature, or
select a decision threshold. Missing data, failed jobs and absent CUDA have
separate statuses or exit errors.
