# ConvNeXt across the full CIFAR-100-C grid

## Results

The frozen ConvNeXt temperature rule admitted images in every corruption
slice. It reached 95% observed precision in one slice with 25 calibration
labels per class and three slices with 100. The enlarged rule reached the
target for severity-one brightness, contrast, and defocus blur. The frozen
SDM gates admitted no images in the full grid at either calibration budget.

| Calibration labels per class | Frozen rule | Slices with admissions | Slices at or above 95% observed precision |
| ---: | --- | ---: | ---: |
| 25 | Raw softmax | 75 / 75 | 3 |
| 25 | Temperature | 75 / 75 | 1 |
| 25 | Identity SDM | 0 / 75 | 0 |
| 100 | Raw softmax | 75 / 75 | 3 |
| 100 | Temperature | 75 / 75 | 3 |
| 100 | Identity SDM | 0 / 75 | 0 |

At 100 labels per class, SDM had lower grouped risk-coverage area in 27
of 75 slices and temperature had lower area in 48. SDM ranked errors
better at all five brightness severities and at contrast severities 1–4.
At 25 labels per class, temperature had lower area in all 75 slices.
The ConvNeXt rank comparison uses identical top-1 predictions for the two
methods. It captures a separate outcome from the frozen admission rule.

Severity-five Gaussian noise gave the lowest admitted precision for both
temperature rules. The enlarged rule covered 3,547 images and got 599
correct (16.89%), compared with 8,073 correct out of 8,488 admissions
(95.11%) on the identical clean test population.

![Temperature admitted accuracy and ConvNeXt SDM ranking difference across 75 CIFAR-100-C slices](assets/cifar-complete-grid.png)

The first two panels show precision among admitted predictions for the
fine-label ResNet and enlarged ConvNeXt temperature gates. In the third
panel, positive values indicate lower area for enlarged ConvNeXt SDM.

The [risk–coverage follow-up](cifar100-risk-coverage.md) reports 95% coverage and calibration error for every slice, with curves for clean data and selected noise severities.

## Protocol

The completed seed-42 ConvNeXt-Tiny checkpoint was evaluated across all
15 CIFAR-100-C corruptions at severities 1–5. Each of the 75 slices
contains all 10,000 official CIFAR-100 test images. The 15 previously
published slices were combined with the remaining 60. The two receipts
match on the checkpoint, calibration inputs, score code, source archive,
and clean and SVHN output hashes. The clean reference uses the same
official CIFAR-100 test population. During recovery, a real inference
batch matched exactly under one and four host threads. The cached neighbor
path also reproduced the original probabilities, decisions, and admissions
on 512 saved corruption patches before processing the remaining slices.

The audit reconciled every fine label and dataset index against the
official archive. It recomputed full and admitted correctness, error
AUROC, and grouped AURC from the saved per-image results. The slices reuse
the same base images and the backbones each use one training seed.

## Reproduce

Use the completed benchmark runs and the
[matched evaluation and recovery instructions](matched-shift-evaluation.md).
Audit both backbones to regenerate the comparison figure.

```bash
python scripts/audit_cifar_corruption_grid.py \
  --resnet /path/to/resnet-first /path/to/resnet-remainder \
  --convnext /path/to/convnext-first /path/to/convnext-remainder \
  --cifar-test /path/to/cifar-100-python/test \
  --output /path/to/new-grid.json --plot /path/to/new-figure.png
```

The [ConvNeXt report](assets/cifar-convnext-complete-grid.json) contains 450
corruption policy rows and six clean reference rows. See the
[complete ResNet report](cifar-resnet-complete-grid.md) for its 600 rows.
