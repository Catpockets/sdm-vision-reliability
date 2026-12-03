# Coverage-matched selection on the archived 20-epoch runs

The four archived ConvNeXt-Tiny classifiers used seed 42, 20 epochs, and
nested calibration sets of 25 and 100 labels per class. The audit verified
all 48,800 official test images, found zero exact pixel matches between the
respective development and test splits, and reproduced the original SDM test
admissions. The comparisons use the protocol from the
[one-epoch CIFAR-10 and SVHN study](cifar10-svhn-matched-coverage.md).

| Test dataset | Calibration labels per class | Frozen SDM errors / admitted | Temperature errors at the exact SDM test count | Frozen matched temperature errors / admitted |
|---|---:|---:|---:|---:|
| MNIST | 25 | 0 / 6,069 | 0 | 0 / 6,417 |
| MNIST | 100 | 0 / 4,981 | 0 | 0 / 4,883 |
| Fashion-MNIST | 25 | 0 / 0 | — | 0 / 0 |
| Fashion-MNIST | 100 | 0 / 0 | — | 0 / 0 |
| KMNIST | 25 | 0 / 3,314 | 0 | 3 / 5,217 |
| KMNIST | 100 | 2 / 3,992 | 2 | 2 / 5,413 |
| EMNIST Balanced | 25 | 0 / 0 | — | 0 / 0 |
| EMNIST Balanced | 100 | 0 / 0 | — | 0 / 0 |

SDM and temperature softmax tied on errors in all four nonempty exact-count
comparisons. The test-count diagnostic fixes the count inside every predicted
class and uses test labels only to count errors. Fashion-MNIST and EMNIST
Balanced had zero frozen SDM admissions at both budgets, so their test-count
comparisons have undefined precision. The calibration-frozen temperature
policies matched every predicted-class count during calibration. Test coverage
still differed in all four nonempty comparisons.
The [class-specific replay](archived-class-specific-selection.md) applies
separate rules to each supported class on the same four checkpoints.

## Reproduce

The exact replay uses the archived run metadata, split indices, checkpoint,
embeddings, test exports, and the reference embedding mean and sample standard
deviation logged by the original run. CPU reduction order affected the mean
when it was recomputed with another thread setting. Using the recorded values
reproduced each saved distance quantile and admission decision. The archive
used Python 3.12.3, PyTorch 2.14.1, torchvision 0.29.1, and MPS.

```bash
python scripts/audit_archived_selection.py \
  --campaign /path/to/2026-10-19 --data /path/to/official-datasets \
  --output /path/to/new-archived-results.json
```

The [machine-readable results](assets/archived-matched-coverage.json) include
source artifact hashes and admission counts for every predicted class.
