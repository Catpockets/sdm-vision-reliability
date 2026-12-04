# Backbone agreement on CIFAR-100-C

ConvNeXt and ResNet predicted the same wrong fine label on 70 of the 71
predictions that class-specific SDM admitted incorrectly under glass blur.
With 100 clean calibration labels per class, requiring exact agreement
discarded one error and 36 correct predictions. Agreement at the CIFAR
superclass level discarded the same error and 30 correct predictions.

| Policy, 100 calibration labels per class | Glass blur correct / admitted | All corruptions correct / admitted | Slices with at least 95% precision and 100 admissions |
| --- | ---: | ---: | ---: |
| Class-specific SDM | 557 / 628 | 123,699 / 124,312 | 63 / 75 |
| Exact fine-label agreement | 521 / 591 | 111,864 / 112,389 | 63 / 75 |
| Superclass agreement | 527 / 598 | 114,414 / 114,966 | 63 / 75 |

Both agreement rules qualified on the same 63 slices as the baseline.
At the same held-out counts in each predicted class, selecting by ConvNeXt
SDM confidence alone yielded 24 fewer expected errors than exact
agreement and 29 fewer than superclass agreement across the grid. Within
glass blur, both confidence controls and both agreement rules yielded
70 errors at their corresponding budgets. The exact-count comparison is
retrospective, with uniform selection within partially used score ties.

At 25 labels per class, both agreement rules kept all 11 correct glass-blur
admissions. Across the full grid, exact and superclass agreement reached
the precision and admission criteria in 41 and 42 slices, respectively,
compared with 44 for the original class-specific SDM rule.

## Protocol

Use the two frozen checkpoints and the same 10,000 official images in each
of the [75 paired corruption slices](cifar-convnext-complete-grid.md).
Start from [ConvNeXt class-specific SDM admissions](cifar100-class-specific-shift.md).
An example passes the exact rule when the backbones predict the same
fine label. It passes the superclass rule when their predicted fine
labels map to the same CIFAR superclass. Both rules return ConvNeXt's fine
prediction and use the original fine-label correctness metric.

The replay uses saved predictions and requires no new calibration fit
for either agreement rule. A serving system would need a ResNet prediction
for each candidate passed to the agreement check. The clean ResNet archive
uses a separate validation cohort, so this comparison covers the paired
corruption runs. Pooling across slices counts image–corruption observations
from the same two checkpoints and test images.

## Reproduce

Supply the frozen ConvNeXt run and both completed corruption receipts
for each backbone. The audit checks both published grids and the
class-specific ConvNeXt admission counts before reporting agreement.

```bash
python scripts/audit_cifar_backbone_agreement.py \
  --run /path/to/convnext-benchmark --data /path/to/prepared-data \
  --convnext /path/to/convnext-first /path/to/convnext-remainder \
  --resnet /path/to/resnet-first /path/to/resnet-remainder \
  --convnext-grid docs/assets/cifar-convnext-complete-grid.json \
  --resnet-grid docs/assets/cifar-resnet-complete-grid.json \
  --class-shift docs/assets/cifar100-class-specific-shift.json \
  --device mps --output /path/to/new-backbone-agreement.json
```

The [evidence JSON](assets/cifar100-backbone-agreement.json) records both
calibration budgets, source hashes, admissions, errors, and exact-count
confidence controls for every slice.
