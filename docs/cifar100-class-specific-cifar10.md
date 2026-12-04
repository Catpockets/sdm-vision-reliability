# Frozen CIFAR-100 admission on CIFAR-10

At 100 clean calibration labels per class, class-specific SDM admitted
**277 of 9,998 CIFAR-10 images (2.77%)**. Calibration-matched temperature
admitted **1,134 (11.34%)**. On clean CIFAR-100 the two policies admitted
3,889 and 3,858 predictions, respectively.

| Labels per class | Frozen policy | Clean CIFAR-100 correct / admitted | CIFAR-10 admissions outside the task |
| ---: | --- | ---: | ---: |
| 25 | Shared SDM | 0 / 0 | 0 |
| 25 | Class-specific SDM | 274 / 274 | 0 |
| 25 | Class-matched temperature | 298 / 301 | 8 |
| 25 | Global temperature | 8,089 / 8,509 | 4,359 |
| 100 | Shared SDM | 0 / 0 | 0 |
| 100 | Class-specific SDM | 3,878 / 3,889 | 277 |
| 100 | Class-matched temperature | 3,807 / 3,858 | 1,134 |
| 100 | Global temperature | 8,073 / 8,488 | 4,310 |

At the same clean test admission count in each predicted class, the
100-label SDM and temperature scores yielded 237 and 1,062 expected
CIFAR-10 admissions, respectively. This diagnostic fits cutoffs on clean
test scores and transfers the same boundary tie fraction to CIFAR-10.

## Protocol

Run the original CIFAR-100 ConvNeXt checkpoint with its frozen preprocessing
on the full CIFAR-10 test set. Screen exact RGB pixel matches against the
official CIFAR-100 development and test sets before counting admissions.
CIFAR-10 test index 1492 matched development and index 9345 matched test
(zero-based). Evaluation uses the remaining 9,998 images. The two tasks
contain related visual categories. These counts measure admission outside
the CIFAR-100 task under this dataset definition.

All thresholds use the original CIFAR-100 calibration data. This extends
the [SVHN](cifar100-class-specific-svhn.md) and
[Fashion-MNIST](cifar100-class-specific-fashion-ood.md) comparisons on the
same checkpoint. The higher admission rates on CIFAR-10 show the dependence
on the evaluation population.

## Reproduce

```bash
python scripts/evaluate_cifar10_ood.py \
  --run /path/to/convnext-benchmark --data /path/to/prepared-data \
  --convnext /path/to/first-receipt /path/to/remainder-receipt \
  --verified-grid docs/assets/cifar-convnext-complete-grid.json \
  --class-shift docs/assets/cifar100-class-specific-shift.json \
  --device mps --batch-size 128 --cifar10-export /path/outside/git/cifar10-ood.npz \
  --output /path/to/new-cifar10-ood-report.json
```

The [evidence JSON](assets/cifar100-class-specific-cifar10.json) records the
export hash, screened indices, original source hashes, and both budgets.
