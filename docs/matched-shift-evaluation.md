# Matched checkpoint evaluation and results collection

PR #23's baseline notebooks are numbered **11/12/13** so PR #29 can use 05–10.
Their legacy artifact filenames (`metrics_05_baselines.json`, etc.) are retained.
Notebook 11 freezes temperature and attainable calibration thresholds before
loading test labels, and records hashes of the checkpoint and output arrays.
Notebooks 12/13 reject changed inputs and assert identical frozen thresholds.
A missing 95% region means no admissions, never threshold zero or a crash.
Older tables need regeneration after the tied-score correction.

Install the shared training environment first: `python -m pip install -r requirements-training.txt`. Use Python 3.12 and a compatible PyTorch/torchvision pair.

## Same model for every method

`python scripts/evaluate_matched_shift.py --help` lists the available options.
The evaluator reuses notebook 04's reviewed metric/SDM functions. ConvNeXt runs
raw softmax, temperature scaling and identity-adaptor SDM on nested 25/100-per-class
calibration tracks. ResNet uses its original temperature fit and the saved
reexpress-sdm fine-100/coarse-20 artifacts; its SDM adaptor may change predictions.
These are distinct method variants and class counts, not interchangeable runs.
ResNet centroid/lower rows select different admission policies on the same fitted
model; both use its central SDM probabilities for probability/ranking metrics.

Before evaluating any condition, the evaluator checks disjoint splits, completion,
original sample identities, and class counts. It replays eight calibration and
eight training examples through the checkpoint and checks logits/embeddings.
ResNet also checks SDM support vectors/labels/IDs and calibration IDs against the
backbone's exports. It records input hashes and frozen calibration rules before
loading clean evaluation labels. Nothing is fitted on SVHN or corruptions.

## Prepare the datasets

Use one local data root outside Git.

- Put the extracted CIFAR-100 Python-format `cifar-100-python` directory in
  `<data-root>/cifar100/`. Torchvision verifies the extracted `train`, `test`,
  and `meta` files. [Official CIFAR-100 download](https://www.cs.toronto.edu/~kriz/cifar.html)
- Put the cropped-digit `test_32x32.mat` in `<data-root>/datasets/svhn/`.
  The evaluator uses only this SVHN split as far-OOD. Torchvision maps the
  source label 10 to digit 0. [Official SVHN downloads](https://ufldl.stanford.edu/housenumbers/)
- Extract the canonical corruption `.npy` arrays and `labels.npy` into
  `<data-root>/CIFAR-100-C/`. Each corruption stores the same official CIFAR-100
  test population in five consecutive blocks of 10,000. [Official CIFAR-100-C archive](https://zenodo.org/records/3555552)

The corruption archive is 2,918,473,216 bytes with MD5
`11f0ed0f1191edbf9fa23466ae6021d3`. Verify it before extracting with Python's
`filter="data"`.

Notebook 04 uses seed 42 and the official CIFAR-100 development split for
37,500 training, 2,500 validation, and 10,000 enlarged calibration images.
The standard calibration track is a nested 2,500-image subset. The separate
official test split supplies clean and corruption evaluation. For ConvNeXt,
training uses a bicubic 224-pixel random crop at scale 0.65–1.0, horizontal
flips, RandAugment (two operations at magnitude nine), ImageNet normalization,
and random erasing with probability 0.25. Evaluation scales the shorter side
to 256 pixels with bicubic interpolation, center-crops to 224, and applies
ImageNet normalization. The ResNet evaluator keeps the 32-pixel input and
uses the training checkpoint's normalization.

Check the prepared files and notebook 04 split manifest before loading a
model. This samples the first and last model input from each dataset and
each standard corruption/severity, verifies the full label populations and
corruption label order, and prints shapes, label ranges, and sample counts.

```bash
python scripts/check_shift_datasets.py --data-root /path/to/data-cache \
  --split-indices /path/to/cifar100_convnext/seed_42/benchmark/split_indices.npz
```

## Run the evaluation

```bash
python scripts/evaluate_matched_shift.py --backbone convnext \
  --run-dir /path/to/cifar100_convnext/seed_42/benchmark \
  --data-root /path/to/data-cache --output-dir /path/to/new/convnext-shift
python scripts/evaluate_matched_shift.py --backbone resnet18 \
  --run-dir /path/to/cifar100_resnet18/seed_42/benchmark/outputs \
  --data-root /path/to/data-cache --output-dir /path/to/new/resnet-shift
```

The fixed full scope is all 15 standard corruptions at all five severities, plus
SVHN test as far-OOD. `--mode smoke` uses smoke checkpoints and only 20 shifted
images per condition; `--corruptions gaussian_noise --severities 1` bounds a real
data check. `--skip-corruptions` checks clean/SVHN only. Smoke metadata is explicitly
`pipeline_check`, and the collector excludes it.

ResNet's clean reference is **validation**; ConvNeXt's is **official test**.
CIFAR-100-C derives from official CIFAR-100 test images and labels. Corruption
results therefore constitute held-out test-derived evidence even when ResNet's
clean official test has not been opened; never tune choices from those results.
Corruption/severity slices reuse the same underlying test images; do not pool them as independent observations.
SVHN rows report false admission and ID-versus-OOD AUROC, with no fabricated CIFAR
accuracy. Coarse-20 classification and fine-100 classification remain separate.

Each condition saves raw logits/embeddings, original indices, confidences,
predictions, admission masks, and metrics. Frozen rule coverage and Wilson 95%
intervals accompany accepted accuracy. AUPRC/AUROC and risk/coverage metrics group
ties; AURC uses the documented step integral. No-region accuracy is undefined.

## Durable training and aggregate evidence

`run_cifar_notebook.py` runs existing notebooks 02/03/04 outside the checkout.
Notebook source and driver hashes are exported. It leaves ResNet's clean official
test sealed, saves SDM artifacts, and exports ConvNeXt raw representations.
ResNet training saves an atomic epoch checkpoint including optimizer, scheduler,
random states, history and source/split/configuration identities. Restarting with
the same arguments resumes the existing final-epoch recipe; incompatible identities
fail. Tests prove interrupted and uninterrupted training produce identical weights.

```bash
python scripts/run_cifar_notebook.py resnet18 --mode benchmark \
  --data-root /path/to/data-cache --output-root /path/to/runs
python scripts/run_cifar_notebook.py resnet18_sdm --mode benchmark \
  --data-root /path/to/data-cache --output-root /path/to/runs
```

For the campaign's existing `status.json` and registered run layout:

```bash
python scripts/collect_experiment_results.py --campaign /path/to/campaign \
  --shift-dirs /path/to/convnext-shift /path/to/resnet-shift \
  --output-dir /path/to/results
```

`experiment_results.csv` includes completed benchmark rows only, with checkpoint
hash, seed, class count, calibration context, evaluation population, metric version,
and source file. Raw softmax is repeated per calibration context for paired
comparisons, not as an independent run. Matching clean rows from the shift evaluator
replace native duplicates. Different checkpoints, class counts, calibration tracks,
or populations have different comparison-group IDs. `experiment_inventory.csv`
records queued, running, failed, stale and excluded pipeline states separately.
An empty benchmark table is honest while training is unfinished.

Prerequisites: PR #27's notebook 04 updates and PR #30's ResNet runtime fixes.
No lead approval/merge or full research result is implied by pipeline checks.

The one-off dependency runner `scripts/run_shift_campaign.py` resumes the canonical
archive download, verifies/extracts it, executes real corruption smoke checks on
CPU, and waits for the training supervisor to finish before starting GPU shift
runs. It refreshes the result/inventory CSVs from completed jobs and records any
failure in its own `status.json`. Use a one-off process supervisor with automatic
restarts disabled; this is a batch dependency chain, not an agent schedule.

For comparison rules, planned tables/figures, uncertainty limits and the report
outline, use the [experiment design and analysis plan](experiment-design.md).

The [full SVHN results](cifar-far-ood-results.md) compare the two completed
CIFAR checkpoints and report both frozen false admissions and diagnostic
cutoffs at matched clean coverage.

The [full-label corruption results](cifar-full-label-corruption-results.md) cover
Gaussian noise, contrast, and JPEG compression at all five severities.

### Resume an interrupted corruption sweep

After the original worker has exited, resume in the same output directory
using the same checkpoint, data root, and device. The clean CIFAR and SVHN
anchors must already be complete.

```bash
python scripts/resume_cifar_corruption_run.py \
  --backbone convnext --run-dir /path/to/benchmark --data-root /path/to/data \
  --output-dir /path/to/interrupted-evaluation --device mps --batch-size 128
```

Recovery recreates the original frozen fit and compares its identities and
thresholds. It reuses a corruption slice only when its metrics and per-image
export reconcile against the official test population. Missing or damaged
slices are recomputed, with atomic replacement of the score and metrics
files. The completion receipt is written after every requested slice passes.
When preprocessing competes with other workloads, `--inference-threads 1`
limits host inference threads after a bitwise comparison on a batch of
real images. Calibration replay and score evaluation keep their original
thread setting. The ConvNeXt option `--cache-exact-neighbors` retains the
reference embeddings and norms on the accelerator. Before using it,
the recovery driver compares probabilities, classifications, and
admissions on 512 saved patches against the original search.

### Reconcile a full grid from multiple receipts

Separate runs can cover disjoint members of the canonical 75-slice grid.
Pass every completed folder for a backbone to the grid audit.

```bash
python scripts/audit_cifar_corruption_grid.py \
  --resnet /path/to/resnet-first /path/to/resnet-remainder \
  --convnext /path/to/convnext-first /path/to/convnext-remainder \
  --cifar-test /path/to/cifar-100-python/test --output /path/to/new-report.json
```

The audit requires each supplied backbone to cover all 75 slices exactly
once and checks the frozen policies, source manifests, and clean/SVHN
anchors across its receipts. A single-backbone audit also works. Supply
both backbones and `--plot /path/to/new-figure.png` for the comparison figure.

The [complete ResNet report](cifar-resnet-complete-grid.md) covers every
corruption family and severity for both label spaces.

The [complete two-backbone comparison](cifar-convnext-complete-grid.md) links
the full ConvNeXt and ResNet reports across all 75 slices.
