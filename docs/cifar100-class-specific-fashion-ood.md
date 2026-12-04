# Frozen CIFAR-100 admission on Fashion-MNIST

We ran the original CIFAR-100 ConvNeXt checkpoint on all 10,000 official
Fashion-MNIST test images as a second out-of-distribution population.
The 100-label class-specific SDM rule falsely admitted **7 images (0.07%)**.
Temperature matched per predicted class on clean calibration falsely
admitted **280 images (2.80%)**. The two rules admitted 3,889 and 3,858
clean CIFAR-100 predictions, respectively.

| Labels per class | Calibration-frozen policy | Clean CIFAR-100 correct / admitted | Fashion-MNIST false admissions |
| ---: | --- | ---: | ---: |
| 25 | Shared SDM | 0 / 0 | 0 |
| 25 | Class-specific SDM | 274 / 274 | 0 |
| 25 | Class-matched temperature | 298 / 301 | 3 |
| 25 | Global temperature | 8,089 / 8,509 | 2,286 |
| 100 | Shared SDM | 0 / 0 | 0 |
| 100 | Class-specific SDM | 3,878 / 3,889 | 7 |
| 100 | Class-matched temperature | 3,807 / 3,858 | 280 |
| 100 | Global temperature | 8,073 / 8,488 | 2,245 |

The same 100-label rules falsely admitted 32 and 733 SVHN images in the
[SVHN replay](cifar100-class-specific-svhn.md). On Fashion-MNIST, five of
the seven class-specific SDM admissions were predicted as Worm, one as
Bottle, and one as Keyboard.

At identical clean test admission counts in every predicted class, the
SDM score gave six expected Fashion-MNIST false admissions and temperature
gave 261 at the 100-label budget. This diagnostic sets its cutoffs from
clean test scores, transferring the same fraction of each boundary tie to
Fashion-MNIST. The frozen counts above use rules fitted entirely on the
original CIFAR calibration data.

## Protocol

Use the same seed-42 checkpoint, trained reference bank, and class rules
from the [full-grid CIFAR study](cifar100-class-specific-shift.md). Convert
each grayscale Fashion-MNIST image to RGB and use the same ConvNeXt
preprocessing as CIFAR-100. Fashion-MNIST labels verify test order. Every
Fashion-MNIST admission counts as a false admission for the CIFAR task.
The results cover one checkpoint and two out-of-distribution test sets
counting the separate SVHN replay.

## Reproduce

Use the original ConvNeXt benchmark and corruption receipts plus the
prepared Fashion-MNIST archives under the data root. The first run writes
the per-image export outside Git. Later runs can reuse it after verifying
the receipt, official indices and labels, and policy scores.

```bash
python scripts/evaluate_cifar_fashion_ood.py \
  --run /path/to/convnext-benchmark --data /path/to/prepared-data \
  --convnext /path/to/first-receipt /path/to/remainder-receipt \
  --verified-grid docs/assets/cifar-convnext-complete-grid.json \
  --class-shift docs/assets/cifar100-class-specific-shift.json \
  --device mps --batch-size 128 --fashion-export /path/outside/git/fashion-ood.npz \
  --output /path/to/new-fashion-ood-report.json
```

The [evidence report](assets/cifar100-class-specific-fashion-ood.json)
records the frozen counts, matched-count diagnostics, and inference receipt.
