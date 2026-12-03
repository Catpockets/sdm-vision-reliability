# A clean-calibrated margin guard under CIFAR-100 corruption

A larger gap between the top two logits did little to improve glass-blur
precision for class-specific SDM. With 100 calibration labels per class, the
90% margin guard reduced clean admissions by 9.7% and moved pooled glass-blur
precision from 88.69% to 88.77%. The 75% guard reduced clean admissions by
24.6% and lowered pooled glass-blur precision to 87.77%.

| Frozen policy, 100 labels per class | Clean correct / admitted | Glass blur correct / admitted across five severities | CIFAR-100-C slices with at least 95% precision and 100 admissions |
| --- | ---: | ---: | ---: |
| Class-specific SDM | 3,878 / 3,889 | 557 / 628 | 63 / 75 |
| Logit margin, 90% retention | 3,504 / 3,513 | 490 / 552 | 62 / 75 |
| Logit margin, 75% retention | 2,929 / 2,933 | 280 / 319 | 61 / 75 |
| SDM confidence, 90% retention | 3,462 / 3,472 | 417 / 482 | 62 / 75 |
| SDM confidence, 75% retention | 2,898 / 2,906 | 267 / 307 | 60 / 75 |

None of the guards reached both 95% precision and 100 admissions in any
glass-blur slice. At severity four, the 75% margin guard removed 39 correct
predictions and three errors. Precision fell from 61/76 (80.26%) to 22/34
(64.71%). At severity three the same guard reached 88/91 (96.70%). The
smaller 25-label track already admitted only 11 glass-blur predictions, all
correct. Both guards lowered its clean and glass-blur admission counts.

## Protocol

Start with [class-specific SDM](cifar100-class-specific-shift.md) and apply
a second cutoff to predictions it would admit. Score these predictions by
the largest logit minus the second-largest logit, or by their SDM
confidence. For each predicted class, choose the threshold on clean
calibration admissions closest to retaining 90% or 75% of that class's
admissions. Round the target to the nearest image and keep score ties
together, preferring fewer admissions if two counts are equally close.
The two scores retained the same number of calibration predictions in
every class at each budget. Each method then uses its frozen thresholds on
the test exports. Both methods keep the same top-1 prediction when they
admit it.

The [glass-blur audit](cifar100-glass-blur-errors.md) motivated this
exploratory comparison. Cutoffs use clean calibration alone. The runs share
one ConvNeXt checkpoint and the same official test images across corruption
slices, so the pooled glass-blur counts include repeated images.

## Reproduce

Use the same checkpoint, prepared data and completed receipts as the
[class-specific audit](cifar100-class-specific-shift.md#reproduce).

```bash
python scripts/audit_cifar_margin_guard.py \
  --run /path/to/convnext-benchmark --data /path/to/prepared-data \
  --convnext /path/to/first-receipt /path/to/remainder-receipt \
  --verified-grid docs/assets/cifar-convnext-complete-grid.json \
  --class-shift docs/assets/cifar100-class-specific-shift.json \
  --device mps --output /path/to/new-margin-guard.json
```

The [evidence JSON](assets/cifar100-margin-guard.json) records both
calibration budgets, the per-class thresholds and calibration counts, and
the test results across all 75 corruption slices.
