# Five random ten-class CIFAR-100 experiments

Class-count follow-up: [#97](https://github.com/Catpockets/sdm-vision-reliability/issues/97).
The earlier ConvNeXt protocol retains issue-35 identifiers in its cached metadata.
This campaign is separate from the ResNet notebooks merged under #35/#36.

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

## Recreate the admission-versus-class-count plot

The additional notebooks in `notebooks/random_cifar100_class_count/` run five
trials at each of **2, 3, 4, 5, 10, 25 classes**. Each trial has one fixed random
class order. Smaller sets are nested inside larger ones. The ten-class set is
exactly the set from the corresponding original trial, allowing its existing
checkpoint and results to be reused. Two-stage random ordering first permutes
the randomly selected ten classes, then permutes the remaining 90 classes. This
keeps each fixed-size subset random while preserving the completed ten-class tasks.

The backend stays **ConvNeXt-Tiny plus frozen identity-adaptor SDM**. This does not
claim to reproduce an unspecified reference model or the learned ResNet adaptor.
All architecture, optimizer, augmentation, epoch count, split/calibration sizes
per class, alpha and training seed remain fixed. Larger K also increases total
training and calibration data, so this is not a fixed-total-data experiment.

From the repository root:

```bash
python scripts/run_class_count_campaign.py --counts 2 --trials 1 --mode smoke --offline
python scripts/run_class_count_campaign.py --mode benchmark --offline
python scripts/run_class_count_campaign.py --mode benchmark --summary-only
```

Use `--counts 2 3 4 5 25` to train only the 25 additional models while including
existing ten-class results in the final report. Default full execution covers all
30 tasks and reuses compatible checkpoints. Each K notebook executes its five
trials. `07_admission_by_class_count.ipynb` reads and plots saved results.

To verify the completed campaign and rebuild its plots from saved results:

```bash
python scripts/run_class_count_campaign.py --mode benchmark --summary-only \
  --require-complete --output-root /path/to/class-count-runs \
  --ten-class-root /path/to/ten-class-runs
```

This checks full 20-epoch checkpoints and test exports. It exits with an
error if any of the 30 benchmark trials are missing, failed, or invalid.

`SDM_CLASS_COUNT_ROOT` / `--output-root` defaults to
`~/.cache/sdm-vision-reliability/runs/random_cifar100_class_count_v1`.
`SDM_TEN_CLASS_ROOT` / `--ten-class-root` identifies the original ten-class
campaign. `SDM_DATA_DIR` chooses the shared CIFAR-100 cache. Checkpoints and
outputs have separate K/trial/mode directories. The class-count manifest freezes
all 30 class sets before training. A changed manifest is rejected.

The summary validates class IDs, mode, protocol, and common training settings
before combining results. It checks the per-image records against the saved
test prediction arrays and recomputes each reported precision, coverage, and
admission count from the saved decisions. Keep each trial's `test_outputs.npz`
and per-image CSV alongside its precision summary and completion receipt.
Each of `admission_alpha95_cal25.png` and
`admission_alpha95_cal100.png` shows:

- X: number of classes, at 2, 3, 4, 5, 10, 25.
- Y: selected-class test coverage of the frozen alpha-0.95 SDM HR rule.
- Colored dots: the five trial outcomes, including zero admissions.
- Line and error bars: arithmetic mean ± one sample standard deviation across
  all five trials; intervals clip to the valid 0–100% range. These are descriptive
  between-trial variation, **not confidence intervals**.

A count with incomplete trials has individual measured dots and an explicit
completion label, but no aggregate mean. Companion `precision_K*.png` figures
retain precision, Wilson intervals, coverage and admitted counts. Summary CSVs
include nonempty-trial counts, and the all-results CSV links each row to its
source metadata. Do not treat undefined precision as 0 or 100%.

Refreshing the summary removes a generated companion plot when that count
has no current results. If every trial is missing or failed, the refresh
keeps the status CSV and removes any previous aggregate CSVs and plots.

These ConvNeXt results use all selected official test images and disjoint image
indices. Unlike the separately merged ResNet subset analysis, this protocol does
not exclude exact duplicate pixels across official splits. Do not mix their
denominators or present these as the screened ResNet results.

### Exact pixel overlap in the class-count trials

The official CIFAR-100 development and test splits contain ten exact RGB
matches. A pair affects a trial only when it selects both the development
label and the test label. Three of the 30 prespecified trials contain a test
image with a matching development copy. All affected trials use 25 classes.

| Trial | Matched test examples | Official test indices, zero-based |
| ---: | ---: | --- |
| 1 | 1 of 2,500 | 1357 |
| 2 | 1 of 2,500 | 1357 |
| 4 | 2 of 2,500 | 2996, 5564 |

In these trials the matching development copies fall in training/reference,
and each pair has different fine labels across the two files. Removing at
most two test examples could move coverage by at most 0.08 percentage points.
The effect on precision depends on which of those images each policy admitted.
The audit compares exact RGB bytes from the official test cohort.
[Audit evidence](assets/cifar100-convnext-class-count-overlap.json)

```bash
python scripts/audit_class_count_overlap.py --data-root /path/to/cifar100 \
  --output /path/to/class-count-overlap.json
```

Add `--campaign-root /path/to/class-count-runs` to calculate precision,
coverage and admission counts before and after excluding matched images.
The replay uses the saved predictions and frozen admissions. It records
the source hashes for each complete trial and flags missing or failed trials.
Precision is `null` for a policy with zero admissions after screening.
