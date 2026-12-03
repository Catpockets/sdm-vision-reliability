# One-epoch CIFAR-10 and in-distribution SVHN

## CIFAR-10 results

ConvNeXt-Tiny correctly classified **9,575 of 10,000 images (95.75%)**.
The frozen admission policies gave the following coverage and precision on
that same official test set.

| Calibration labels per class | Policy | Correct / admitted | Coverage | Precision |
|---:|---|---:|---:|---:|
| 25 | Raw softmax | 9,568 / 9,977 | 99.77% | 95.90% |
| 25 | Temperature softmax | 9,570 / 9,981 | 99.81% | 95.88% |
| 25 | SDM | 3,474 / 3,476 | 34.76% | 99.94% |
| 100 | Raw softmax | 9,575 / 9,995 | 99.95% | 95.80% |
| 100 | Temperature softmax | 9,572 / 9,990 | 99.90% | 95.82% |
| 100 | SDM | 4,053 / 4,055 | 40.55% | 99.95% |

SDM had lower area under the risk–coverage curve and higher error AUROC
than both softmax baselines at both label budgets. With 100 labels per class,
SDM's AURC was 0.00395 versus 0.00830 for temperature softmax, and error AUROC
was 0.9391 versus 0.8922. Temperature softmax had lower NLL and ECE at both
budgets. Each policy operates at its own calibration-frozen coverage.

## SVHN results

ConvNeXt-Tiny correctly classified **24,589 of 26,032 images (94.46%)**.
The frozen admission policies gave the following coverage and precision on
that same official test set.

| Calibration labels per class | Policy | Correct / admitted | Coverage | Precision |
|---:|---|---:|---:|---:|
| 25 | Raw softmax | 23,924 / 24,778 | 95.18% | 96.55% |
| 25 | Temperature softmax | 23,806 / 24,607 | 94.53% | 96.74% |
| 25 | SDM | 2,122 / 2,127 | 8.17% | 99.76% |
| 100 | Raw softmax | 24,113 / 25,071 | 96.31% | 96.18% |
| 100 | Temperature softmax | 24,080 / 25,026 | 96.14% | 96.22% |
| 100 | SDM | 3,433 / 3,442 | 13.22% | 99.74% |

With 100 calibration labels per class, SDM achieved the lowest area under
its risk–coverage curve (0.00853 versus 0.00980 for temperature softmax)
and the highest error AUROC (0.9196 versus 0.8983). At 25 labels per class,
SDM had the highest area under the risk–coverage curve (0.01685). Temperature
softmax had lower test NLL and ECE than SDM at both calibration budgets.
The policy rows show each method's calibration-frozen operating point and
span different test coverages.

The [coverage-matched comparison](cifar10-svhn-matched-coverage.md) compares temperature softmax with SDM at the same admission count within each predicted class.

## Protocol

The protocol uses ImageNet-pretrained ConvNeXt-Tiny with one full epoch of
fine-tuning, seed 42, and the dataset-specific transforms from notebooks
14 and 19. The planned 20-epoch experiments remain a separate training
budget. Each run reserves 25 validation images per class and nested
calibration sets of 25 and 100 labels per class from the official training
split. The remaining 48,750 CIFAR-10 and 72,007 SVHN training images
provide training and SDM reference support. The official test sets contain
10,000 and 26,032 images, respectively. The official development and test populations had zero exact pixel
matches for each dataset.

The notebooks fit temperatures and SDM regions before loading the official
test data. The audit independently checks the official labels, split
partition, completed epoch receipt, ranking metrics and SDM admissions.
It also fits confidence-only cutoffs to the original calibration logits
with at least 100 admissions at 95% observed precision and measures their
test admissions. The SDM region uses its original classwise criterion.

SVHN is a ten-class digit task in this experiment. It is also evaluated
separately as [far-OOD for the CIFAR-100 checkpoints](cifar-far-ood-results.md).

## Reproduce

Use the prepared offline images and pretrained ConvNeXt weights described
in the [dataset notebook instructions](dataset-reliability-notebooks.md).
Set an unused output root to isolate the one-epoch protocol.

```bash
for dataset in svhn cifar10; do
  SDM_EPOCHS=1 python scripts/run_dataset_notebook.py \
    --dataset "$dataset" --mode benchmark --offline \
    --data-root /path/to/data-root --output-root /path/to/one-epoch-runs
done
python scripts/audit_id_one_epoch.py \
  --cifar10 /path/to/cifar10/benchmark --svhn /path/to/svhn/benchmark \
  --data /path/to/data-root/datasets --output /path/to/new-summary.json
```

The [report](assets/cifar10-svhn-one-epoch.json) records counts, metrics,
frozen policies, and the input artifact hashes.

Use `--replay-sdm` to reconstruct the rules and verify every test admission.
New notebook exports contain the calibration nearest distances and similarity
counts needed to replay the rule on CPU. Older exports fall back to searching
the saved development embeddings on the recorded backend. Both calibration
tracks matched every saved admission on MPS across all 36,032 test images in
the original runs.

Use `--rebuild-neighbors` to rerun the calibration search on the recorded
backend, compare it against the saved calibration signals when present, and
then replay the rules. The test-side replay uses the saved nearest distances
and similarity counts in both cases.
