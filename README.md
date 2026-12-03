# SDM Vision Reliability

Building reliable vision models with **Similarity-Distance-Magnitude (SDM)** uncertainty estimation, selective prediction, and out-of-distribution detection.

## Overview

Modern deep learning models can achieve strong benchmark accuracy while still making highly confident predictions on corrupted, ambiguous, or out-of-distribution inputs.

This project investigates whether the **Similarity-Distance-Magnitude (SDM)** framework can improve reliability in multi-class computer vision systems by identifying predictions that should not be trusted.

The goal is to build models that can selectively abstain from uncertain predictions while maintaining high accuracy on the predictions they do accept.

## Project Documents

- [Start here: CIFAR-100 EDA notebook](notebooks/01_cifar100_eda.ipynb)
- [Train a ResNet-18 CNN on CIFAR-100](notebooks/02_cifar100_cnn_resnet18.ipynb)
- [SDM on the ResNet-18: first experiment](notebooks/03_sdm_resnet18.ipynb)
- [Retrain the ResNet-18 with 100 calibration images per class](notebooks/04_cifar100_resnet18_cal100.ipynb)
- [SDM with 100 calibration images per class](notebooks/05_sdm_resnet18_cal100.ipynb)
- [SDM behind a 90% confidence gate](notebooks/06_sdm_resnet18_cal100_gated.ipynb)
- [SDM on the classes the ResNet handles well](notebooks/07_sdm_resnet18_cal100_selected_classes.ipynb)
- [Train a ResNet-18 on Imagenette (larger images)](notebooks/08_imagenette_resnet18.ipynb)
- [SDM on Imagenette, compared with CIFAR-100](notebooks/09_sdm_resnet18_imagenette.ipynb)
- [Summary: Imagenette against CIFAR-100 (accuracy, calibration, coverage, SDM)](notebooks/10_summary_imagenette_vs_cifar100.ipynb)
- [Number of classes: CIFAR-10 against Imagenette, K = 2 to 10, softmax against SDM](notebooks/11_class_count_sweep.ipynb) (results from `python experiments/class_sweep.py`)
- [Random ten-class CIFAR-100 draws and aggregate precision plots](notebooks/cifar100_random_subset_summary.ipynb)
- [Experiment design: from-scratch ResNet-18 as the primary model](docs/experiment-design.md)
- [Initial project idea and requirements](docs/project-brief.md)
- [Allen Schmaltz’s research overview and attached poster](docs/allen-schmaltz-sdm.md)
- [PathMNIST center calibration experiment](docs/pathmnist-center-calibration.md)
- [Pinned upstream SDM checkout](docs/upstream-sdm.md)
- [Matched checkpoint shift evaluation, notebooks 11–13, and results collection](docs/matched-shift-evaluation.md)
- [Upstream SDM research code](https://github.com/ReexpressAI/sdm_activations)
- [Project issues and starter tasks](https://github.com/Catpockets/sdm-vision-reliability/issues)

## Random ten-class CIFAR-100 draws

Open experiment notebooks [1](notebooks/cifar100_random_subset_1.ipynb),
[2](notebooks/cifar100_random_subset_2.ipynb), [3](notebooks/cifar100_random_subset_3.ipynb),
[4](notebooks/cifar100_random_subset_4.ipynb), and [5](notebooks/cifar100_random_subset_5.ipynb),
then open the aggregate notebook. With the training requirements installed, run a one-epoch
smoke check against the prepared dataset with:

```bash
python experiments/cifar100_subsets.py --draw 1 --data-dir /path/to/cifar100
```

Add `--benchmark` for the fixed 40-epoch experiment and repeat for draws 1–5.
Use `--out` to choose a fresh artifact root. Standard and enlarged calibration
use 25 and 100 images per class, respectively. Predictions, split indices, frozen
parameters and run status are saved outside version control. Metrics exclude official-test
images whose pixels exactly match any image in that draw’s training or calibration sets.
Those predictions and their exclusion flags remain in the export. The results are
exploratory evidence for the sampled classes. See [issue #35](https://github.com/Catpockets/sdm-vision-reliability/issues/35).

Use `python scripts/audit_subset_sdm_regions.py --help` to explain each saved SDM region.
The calibration-only audit counts class support and lower-tail scores at every candidate
similarity cutoff and identifies classes that prevent a shared reliability region.

Use `python scripts/evaluate_class_local_sdm.py --help` to compare that shared SDM rule with
class-specific cutoffs. The script freezes per-class gates on calibration, then reports
screened held-out precision, coverage, and counts by predicted class. Temperature
controls use thresholds frozen to match each SDM policy's calibration budget
within the predicted class. A retrospective comparison also matches the eligible
test call counts within class to check score ranking at equal held-out coverage.

Use `python scripts/evaluate_class_local_corruption.py --help` to replay the same
frozen policies on CIFAR-100-C Gaussian noise and motion blur at severities 1, 3,
and 5. Supply the subset benchmark, the routing receipt with calibration
budgets, the screening receipt, and the clean and corrupted dataset roots. The script checks the
clean checkpoint replay and scores the same image IDs and clean-derived
exclusions in every condition. It writes per-draw, per-policy precision and
coverage plus per-image predictions and admission masks.

To compare two-stage routing from saved subset predictions and the full-class ConvNeXt campaign,
see `python scripts/evaluate_subset_cascade.py --help`. The audit reports full-coverage accuracy
and fallback calls for SDM, confidence routing with calibration-frozen cutoffs and retrospectively
matched budgets, and each standalone classifier. It binds the inputs to the existing benchmark evidence and screens
test images against the development population of both classifiers.

Use `python scripts/benchmark_subset_cascade.py --help` to reproduce the latency measurement
from the same checkpoints and routing audit. Timings cover preprocessing, synchronized inference,
routing and fallback from decoded in-memory images through CPU predictions. Set batch sizes to
measure the crossover and use `--compare-sdm-cache` to time the cached reference calculations.

Use `python scripts/benchmark_streaming_cascade.py --help` to replay single-image arrivals using
live inference and deadline-based batching. The per-image exports record batch-fill wait,
worker backlog, inference duration, and total arrival-to-prediction latency.
Add `--compare-periodic-arrivals` to interleave Poisson and evenly spaced
streams with the same images, request count and trace duration. The report
adds an arrival-pattern field to each stream and aggregate.
Use `python scripts/audit_queue_deadlines.py --help` to pair requests from a
saved replay and count how often each route meets a response deadline. The
audit compares all routes with equally batched ConvNeXt and reports correct
predictions delivered by the deadline.
Pass `--response-deadline-ms 100 --fallback-reserve-ms 30` to compare the
normal cascades with deadline-aware variants. After ResNet and routing score
computation, the variants keep the ResNet prediction when an otherwise
delegated request has less than 30 ms left in its response budget. The
batch still returns together. The report includes withheld fallback calls
and correct predictions delivered by the response deadline.
Supply multiple values, such as `--fallback-reserve-ms 10 30 50`, to
interleave several reserves in one replay. Add `--include-resnet-only` to
compare a route that returns the ResNet prediction without scoring or
fallback. The deadline audit reports which configurations are on the
observed tradeoff between overall accuracy and correct on-time responses.
Add `--compare-skip-expired` to compare each guarded cached SDM route
with a variant that skips SDM score computation when no request can use
fallback after ResNet inference. If any request still has enough time,
the worker computes SDM scores and checks the budget again before fallback.
Use `python scripts/benchmark_expired_score_cost.py --help` to time both paths
on identical batches with fallback disabled and record the paired durations.
Add `--compare-score-eligible` to test scoring only requests with remaining
fallback budget. The worker rechecks that budget before fallback. To measure
mixed batches directly, use `benchmark_expired_score_cost.py --sizes 8
--eligible-counts 1 4 7` with the same checkpoint inputs.
Add `--compare-suffix` to that direct benchmark to test a contiguous slice
against gathering the same suffix and against full scoring. The live
`--compare-score-suffix` option uses a slice for contiguous eligible requests
and gathers rows if the mask is noncontiguous.
To test the replay output and deadline audit with a simulated clock and
models, run `python -m unittest discover -s tests -p test_streaming_cli.py`.
The fixture uses no saved checkpoints or datasets.

Use `python scripts/evaluate_corruption_cascade.py --help` to measure the
full-coverage cascades on the same clean and corrupted inputs. Regenerate the
primary corruption export with the current script to include the per-draw
file digests. Pass the ConvNeXt benchmark checkpoint and clean test export
and the same routing receipt. The evaluator verifies the clean ConvNeXt replay,
restricts its logits to the known ten-class set for each draw, and measures
fallback calls and paired correctness gains and losses against ConvNeXt alone.

Use `python scripts/evaluate_noise_guard.py --help` to replay a pixel-based
override for the ConvNeXt fallback. It freezes the 99th-percentile score from
the clean validation split and switches flagged inputs to ResNet. Supply the
saved primary and full-cascade corruption outputs, their routing receipt, and
the matching ConvNeXt split export. Results include the number of overrides,
the resulting fallback calls, and paired gains and losses for each policy.

For the transfer experiment, pass `--panel transfer` to
`evaluate_class_local_corruption.py` to select clean inputs and shot noise,
impulse noise and JPEG compression at severities 3 and 5. The cascade and
override evaluators read the panel from the saved receipt. Pass the original
`frozen-guard.json` via `--frozen-guard` to require the exact same cutoff and
validation split.

Use `python scripts/audit_fallback_allocation.py --help` to compare each
cascade policy against uniform random assignment at the same ConvNeXt call
count. The audit also computes the best assignment with access to both
models' correctness labels, an upper bound for retrospective analysis.
Pass one or more `cascade.json` receipts from the same routing replay.

To compare two-stage routing from saved subset predictions and the full-class ConvNeXt campaign,
see `python scripts/evaluate_subset_cascade.py --help`. The audit reports full-coverage accuracy
and fallback calls for SDM, confidence routing with calibration-frozen cutoffs and retrospectively
matched budgets, and each standalone classifier. It binds the inputs to the existing benchmark evidence and screens
test images against the development population of both classifiers.

## Research Question

Can SDM-based uncertainty estimation improve the reliability of multi-class vision models under distribution shift and out-of-distribution conditions?

## Project Goals

* Apply SDM uncertainty estimation to multi-class image classification
* Evaluate model confidence under corrupted and out-of-distribution inputs
* Compare SDM against standard confidence and calibration methods
* Measure the tradeoff between prediction coverage and reliability
* Identify high-reliability prediction regions
* Explore extensions to multimodal vision-language models

## Datasets

Initial experiments will focus on:

* **CIFAR-100** — primary multi-class classification benchmark
* **CIFAR-100-C** — corrupted-image robustness benchmark
* **SVHN** — out-of-distribution evaluation dataset

Potential future work may include vision-language model hallucination benchmarks such as **POPE**.

## Methods

The project may evaluate techniques including:

* Similarity-Distance-Magnitude (SDM)
* Selective prediction
* Out-of-distribution detection
* Confidence calibration
* Temperature scaling
* Conformal prediction
* Deep feature-space analysis
* Vision Transformers
* Convolutional neural networks

## Evaluation

Key metrics may include:

* Classification accuracy
* Conditional accuracy
* Coverage
* Risk-coverage curves
* Expected calibration error
* Out-of-distribution detection performance
* Abstention rate
* False-confidence / catastrophic-error rate

A primary objective is to determine whether a model can maintain a target reliability level, such as **95% accuracy on admitted predictions**, while rejecting uncertain inputs. This is a research target, not an established guarantee for arbitrary distribution shifts. Experiments must report coverage alongside accuracy, uncertainty in the estimates, and the assumptions behind any claimed guarantee.

## Tech Stack

The primary language for this project is **Python**.

Expected tools and libraries include:

```text
Python
PyTorch
torchvision
NumPy
pandas
scikit-learn
Matplotlib
Jupyter
```

Additional libraries may be introduced as the project evolves.

## Repository Structure

Start with the notebook to get familiar with the data:

```text
sdm-vision-reliability/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_cifar100_eda.ipynb
│   ├── 02_cifar100_cnn_resnet18.ipynb
│   ├── 03_sdm_resnet18.ipynb
│   ├── 04_cifar100_resnet18_cal100.ipynb
│   ├── 05_sdm_resnet18_cal100.ipynb
│   ├── 06_sdm_resnet18_cal100_gated.ipynb
│   ├── 07_sdm_resnet18_cal100_selected_classes.ipynb
│   ├── 08_imagenette_resnet18.ipynb
│   ├── 09_sdm_resnet18_imagenette.ipynb
│   ├── 10_summary_imagenette_vs_cifar100.ipynb
│   └── 11_class_count_sweep.ipynb
├── src/sdm_vision/          # shared code for the class-count sweep
├── experiments/
│   └── class_sweep.py       # trains and evaluates the 54 sweep runs
└── docs/
    ├── experiment-design.md
    ├── project-brief.md
    ├── allen-schmaltz-sdm.md
    └── assets/
        └── poster.png
```

The notebook explores CIFAR-100 training images, class names, class balance, and
pixel values. It includes questions for the team to discuss before modeling.

The ResNet-18 notebook trains a CNN from scratch with PyTorch, using the same
training/validation/calibration split as the ConvNeXt baseline. It fits temperature
scaling and a 95%-selective-accuracy abstention threshold on the calibration split and
checks both on validation, as the baseline for SDM. It saves the model and its
validation/calibration logits and embeddings to `outputs/` (ignored by Git). Training
takes about 30 minutes on an Apple-silicon or NVIDIA GPU.

The SDM notebook applies the `reexpress-sdm` estimator to the ResNet-18's embeddings,
on all 100 classes and on the 20 broader groups, and compares it with the
temperature-scaled softmax baseline on the same validation images. Run the ResNet-18
notebook first; the SDM notebook takes about 12 minutes.

## Getting Started

```bash
git clone https://github.com/Catpockets/sdm-vision-reliability.git
cd sdm-vision-reliability
```

### Open the first-look notebook

Use Python 3.12. From the repository folder, create an environment outside the
repository, install the dependencies, and start JupyterLab:

```bash
python3.12 -m venv ~/.venvs/sdm-eda
source ~/.venvs/sdm-eda/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab notebooks/01_cifar100_eda.ipynb
```

On Windows PowerShell, use these first two commands instead:

```powershell
py -3.12 -m venv "$HOME\.venvs\sdm-eda"
& "$HOME\.venvs\sdm-eda\Scripts\Activate.ps1"
```

In JupyterLab, choose **Kernel → Restart Kernel and Run All Cells**. The first run
unpacks `data/cifar-100-python.tar.gz` if you have put the official archive there;
otherwise it downloads about 161 MB of CIFAR-100 data from a Kaggle mirror via
`kagglehub` (no Kaggle account needed) into `~/.cache/kagglehub/`. Later runs reuse
the files, and the notebook checks each one against the official checksums. No GPU
setup is required.

You will see image and class galleries, dataset dimensions, label counts, and
color histograms. Try changing `CLASS_NAME` and write your observations in the
last cell. This first notebook uses only training data; the test set and
corruption/OOD experiments are reserved for later work.

Keep downloaded data and local environments outside Git; the `.gitignore` already
excludes `data/`. The notebook is saved with cleared outputs; use **Run All** to populate
the tables and plots. Clear outputs before committing notebook edits.

For project context, read the [project brief](docs/project-brief.md) and
[research reference](docs/allen-schmaltz-sdm.md).

## Dataset reliability notebooks 14–19

The six independent reliability notebooks apply notebook 04's precision/recall,
temperature, calibration, selective-prediction, confusion, and recall-versus-coverage
comparisons to different datasets:

| Notebook | Dataset |
|---|---|
| [14](notebooks/14_cifar10_sdm_calibration_comparison.ipynb) | CIFAR-10 |
| [15](notebooks/15_mnist_sdm_calibration_comparison.ipynb) | MNIST |
| [16](notebooks/16_fashion_mnist_sdm_calibration_comparison.ipynb) | Fashion-MNIST |
| [17](notebooks/17_kmnist_sdm_calibration_comparison.ipynb) | KMNIST |
| [18](notebooks/18_emnist_balanced_sdm_calibration_comparison.ipynb) | EMNIST Balanced |
| [19](notebooks/19_svhn_sdm_calibration_comparison.ipynb) | SVHN |

With a compatible PyTorch/torchvision training environment active:

```bash
python -m pip install -r requirements-training.txt
python -m jupyterlab notebooks/14_cifar10_sdm_calibration_comparison.ipynb
```

Full runs train a separate ConvNeXt-Tiny model per dataset; GPU execution is
recommended. For a small pipeline check, use
`python scripts/run_dataset_notebook.py --dataset mnist --mode smoke`.
See [setup, evaluation protocol, and saved artifacts](docs/dataset-reliability-notebooks.md)
for all metrics, offline preparation, cache locations, and validation details.

## Status

🚧 **Active Research Project**

The methodology, experiments, and repository structure will evolve throughout development.

## Regression tests

GitHub Actions runs the CPU regression suite on pull requests and pushes to
`main`. After installing `requirements-training.txt` in your Python 3.12
environment, run the same tests from the repository root.

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

The suite uses small fixtures and runs without dataset or model downloads.

## Team

UC Berkeley Master of Information and Data Science (MIDS) Capstone Project

Randell, Yiwen, and Karim. Original team annotations and presentation placeholders are in the [project brief](docs/project-brief.md).

## Acknowledgments

This project builds on research into the **Similarity-Distance-Magnitude (SDM)** framework and broader work in uncertainty estimation, selective prediction, model calibration, and out-of-distribution detection.

## Random ten-class CIFAR-100 experiments

[Five trial notebooks and an aggregate precision plot](notebooks/random_cifar100_10class/)
train fresh classifiers on five seeded random selections of ten classes. All
outcomes remain visible, including zero SDM coverage. See the
[protocol and run commands](docs/random-cifar100-subsets.md).

The [class-count notebooks](notebooks/random_cifar100_class_count/) extend the same
five trials to 2, 3, 4, 5, 10, and 25 nested classes and plot SDM admission at
alpha 0.95 against class count, with individual trials and mean ± one standard deviation.
