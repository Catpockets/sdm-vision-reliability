# Five random ten-class CIFAR-100 experiments

Issue [#35](https://github.com/Catpockets/sdm-vision-reliability/issues/35).

The five notebooks in `notebooks/random_cifar100_10class/` each train a fresh
ImageNet-pretrained ConvNeXt-Tiny classifier on ten randomly selected CIFAR-100
classes. They reproduce notebook 04's frozen identity-adaptor SDM protocol.
They do not reuse the old 100-class classifier or train a learned SDM adaptor.

## Protocol

Draw seeds 3501–3505 each select ten unique classes from all 100 without replacement.
Draws may overlap. `selection_manifest.json` freezes all five selections before
fitting. No known difficult classes are removed, and no draw is repeated until it
works. Local labels 0–9 follow sorted original CIFAR-100 IDs. Per-trial manifests
include the original IDs and names.

All trials use training seed 42 and the same 20-epoch ConvNeXt settings as notebook
04. Each selected class supplies 375 training, 25 validation, and 100 calibration
images. The smaller calibration track uses the first 25 of those 100. Original
class ID seeds the split RNG, so overlapping classes keep the same image splits.
Validation selects the checkpoint. SDM, temperatures and ordinary baseline
admission thresholds fit on calibration. Only then does each run load its 1,000
selected-class official test images.

This is an **exploratory class-composition experiment**. These official test data
have already appeared in previous experiments. Overlap between trials means they
are not five independent estimates, and a successful draw is not evidence of
reliability on the other 90 classes. Report all five trials and coverage, including
zero-coverage outcomes. A 95% target is not a distribution-shift guarantee.

## Run

Use the training environment described in `requirements-training.txt`. From the
repository root:

```bash
python scripts/run_random_subset_notebooks.py --mode smoke --trials 1 --offline
python scripts/run_random_subset_notebooks.py --mode benchmark --offline
```

Omit `--offline` to allow CIFAR-100 and ImageNet weight downloads. Offline mode
requires both caches and fails rather than substituting random weights. A full
campaign trains five models. CUDA is recommended; CPU and MPS remain supported.

Open each of the five trial notebooks and **Restart Kernel and Run All**, or run
them headlessly as above. The sixth notebook, `06_precision_summary.ipynb`, only
aggregates saved results. To update the plot without training:

```bash
python scripts/run_random_subset_notebooks.py --mode benchmark --summary-only
```

Use `--trials 3` for one experiment. A completed compatible checkpoint is reused;
interrupted training resumes from the last durable epoch. The notebooks reuse
notebook 04's checkpoint identity guards. A changed configuration requires a new
output root or explicit `SDM_FORCE_RETRAIN=1`. Do not change settings based on test
results and then present the same test data as a fresh confirmation.

`--data-root` / `SDM_DATA_DIR` choose the CIFAR cache. `--output-root` /
`SDM_RUN_DIR` choose a **campaign root**, with `trial_01`–`trial_05` and separate
`benchmark` / `smoke` subdirectories. The default root is
`~/.cache/sdm-vision-reliability/runs/random_cifar100_10class_v1`.
The CLI reports failures, continues the remaining trials, and exits nonzero if
any requested trial fails. The summary displays all five statuses and explicitly
labels incomplete campaigns. No missing precision scores are fabricated.

Smoke mode uses ten classes with 2 training, 1 validation, nested 1/2 calibration,
and 2 test images per class. It trains one epoch capped at two batches, but exports
all small splits so every class participates. Smoke metrics are pipeline checks
only and are isolated from benchmark aggregation.

## Plots and saved evidence

Each trial saves:

- `precision_coverage.png`: micro precision versus attainable coverage, for raw
  softmax, both temperature tracks, and both SDM confidence tracks. Equal scores
  enter together. These are retrospective curves, not test-fitted deployment rules.
- `precision_comparison.png` and `precision_summary.csv`: precision, descriptive
  95% Wilson intervals, coverage, correct admissions, total admissions, and recall
  for the full softmax classifier, both calibration-fitted 95%-target temperature
  rules, and both SDM HR rules. The rules need not achieve equal test coverage.
- Per-image results, original test/reference indices, original and remapped labels,
  split manifests, class names, logits/embeddings, fitted-temperature diagnostics,
  calibration/HR summaries, and the existing notebook 04 metric tables.
- `experiment_metadata.json`: written last, after successful output generation.
  A failed CLI run records `failure.json`. The summary accepts only compatible
  protocol, selections, mode and training configurations.

The campaign summary saves `precision_comparison_benchmark.png` and
`precision_summary_benchmark.csv` (or separately named smoke outputs).
Micro precision equals accuracy among admitted images. With no admissions it is
undefined and appears as “none”, alongside zero coverage. Descriptive Wilson
intervals do not provide simultaneous coverage across the five overlapping trials.

## Maintenance and validation

The generator copies visible source cells from notebook 04, adapts class counts
and data splits, and adds precision reporting. It never edits existing notebooks.
To regenerate after an intentional protocol update:

```bash
python scripts/build_random_subset_notebooks.py
python -m unittest discover -s tests -p 'test_random_subset_experiments.py' -v
python -m unittest discover -s tests
```

Keep notebook outputs cleared in Git. Full-run artifacts live outside the repo.
