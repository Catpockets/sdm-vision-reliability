# What class-specific SDM admitted under glass blur

At 100 clean calibration labels per class, glass blur accounted for all five
slices where [class-specific SDM](cifar100-class-specific-shift.md) fell below
95% observed precision. Pairing each blurred image with the same clean test
image traced 66 of the 71 admitted errors to predictions that had been correct
on clean input. The gate had admitted the clean version of 59 of those 71
error observations.

Leopard accounted for 67 of the 71 wrong admissions. The largest confusions
were lion → leopard (44 observations) and tiger → leopard (14). In 62 of the
71 errors the predicted class still had the correct CIFAR superclass. These
count as errors for the fine-label task.

| Glass-blur severity | Correct / admitted | Correct / admitted among leopard predictions | All leopard predictions |
| ---: | ---: | ---: | ---: |
| Clean | 3,878 / 3,889 | 58 / 59 | 108 |
| 1 | 134 / 151 | 34 / 50 | 929 |
| 2 | 134 / 151 | 36 / 52 | 868 |
| 3 | 158 / 170 | 25 / 36 | 534 |
| 4 | 61 / 76 | 15 / 30 | 991 |
| 5 | 70 / 80 | 16 / 25 | 674 |

The increase from 108 clean leopard predictions to 534–991 per blur slice
comes from the backbone's top-1 output. The frozen gate then admitted 25–52
leopard predictions per slice. Among the 34 unique images that produced a
wrong admission, 17 did so at multiple severities and two did so at all five.
The five slices reuse the same 10,000 images and one ConvNeXt checkpoint, so
the 71 errors count image–severity observations.

The 25-label gate admitted 11 predictions across the five slices and all
11 were correct. This track accepted at most four images in any glass-blur
slice. Both tracks use the previously fitted rules.
The [margin-guard replay](cifar100-margin-guard.md) tests whether clean-only
confidence or top-two logit cutoffs can improve precision under this shift.
The [backbone-agreement replay](cifar100-backbone-agreement.md) tests whether
a second frozen model can catch the admitted errors.

## Reproduce

Use the [verified full grid](cifar-convnext-complete-grid.md) and [class-specific
report](assets/cifar100-class-specific-shift.json). The audit matches the clean
and blur test IDs and labels to the official test set, verifies the export
hashes, and checks that the per-image replay reproduces the published counts.

```bash
python scripts/audit_cifar_glass_blur.py \
  --run /path/to/convnext-benchmark --data /path/to/prepared-data \
  --clean-receipt /path/to/first-receipt --blur-receipt /path/to/remainder-receipt \
  --verified-grid docs/assets/cifar-convnext-complete-grid.json \
  --class-shift docs/assets/cifar100-class-specific-shift.json \
  --device mps --output /path/to/new-glass-blur-errors.json
```

The [evidence JSON](assets/cifar100-glass-blur-errors.json) contains both
calibration tracks, class counts, admission transitions, and error recurrence.
