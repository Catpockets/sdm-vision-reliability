# Class-specific SDM on CIFAR-100-C

Clean-calibrated class-specific SDM recovered admissions in all 75 corruption
slices with 100 calibration labels per class. It reached at least 95%
observed precision in 70 slices, including 63 with at least 100 admissions.
The original shared SDM rule had zero admissions. All five precision misses
were under glass blur, where precision ranged from 80.26% to 92.94%.
The [paired glass-blur audit](cifar100-glass-blur-errors.md) traces these misses
back to the clean images and shows which classes absorbed the errors.

| Calibration labels per class | Frozen rule | Slices with admissions | Slices at 95% precision or above | Slices at 95% precision or above with at least 100 admissions |
| ---: | --- | ---: | ---: | ---: |
| 25 | Shared SDM | 0 | 0 | 0 |
| 25 | Class-specific SDM | 72 | 72 | 44 |
| 25 | Class-matched temperature | 75 | 69 | 60 |
| 25 | Global temperature | 75 | 1 | 1 |
| 100 | Shared SDM | 0 | 0 | 0 |
| 100 | Class-specific SDM | 75 | 70 | 63 |
| 100 | Class-matched temperature | 75 | 53 | 53 |
| 100 | Global temperature | 75 | 3 | 3 |

The 25-label calibration track supported rules for four predicted classes.
On clean CIFAR-100 it admitted 274 of 10,000 examples and classified all 274
correctly. The 100-label track supported 82 classes and admitted 3,889 clean
examples with 11 errors. Under severity-five Gaussian noise its 14 admissions
were all correct. The [retrospective ranking diagnostic](cifar100-risk-coverage.md)
found 184 qualifying examples in that slice using test labels to find the
cutoff.

The class-matched temperature rule reproduced the class-specific SDM admission
count in each predicted class on clean calibration. Its coverage could diverge
under shift. A separate comparison gave temperature the same held-out admission
count in every predicted class, with random selection within any partial score
tie. Across nonempty slices, class-specific SDM made fewer errors than the
temperature control's expected error count in 56 of 72 slices at the smaller
budget and 74 of 75 at the larger budget. The other slices tied. This
held-out count comparison measures score ranking at a common budget.

## Protocol

Use the same seed-42 ConvNeXt checkpoint, reference bank, and nested clean
calibration cohorts as the [verified corruption grid](cifar-convnext-complete-grid.md).
Each predicted class gets its own similarity cutoff and score floor when the
original lower-tail criterion passes with at least 20 retained calibration
examples of that true class. The fit scans positive similarity cutoffs from
lowest to highest. The 20-example requirement follows the earlier
[class-specific recovery study](calibration-rule-recovery.md). All rules are
fitted before evaluation. Test labels are used for scoring.

Each corruption slice reuses the same 10,000 official CIFAR-100 test images.
These paired observations cover one checkpoint and one calibration
split per budget. The precision counts describe those paired test slices.

## Reproduce

Use the completed benchmark and prepared CIFAR data from the
[shift protocol](matched-shift-evaluation.md) with both verified ConvNeXt
corruption receipts. The audit replays clean calibration on MPS, checks the
checkpoint and fit against the receipts, and reconciles the published grid.
It recomputes neighbor signals for every evaluation example that can clear
the class score floor.

```bash
python scripts/audit_cifar_class_shift.py \
  --run /path/to/convnext-benchmark --data /path/to/prepared-data \
  --convnext /path/to/first-receipt /path/to/remainder-receipt \
  --verified-grid docs/assets/cifar-convnext-complete-grid.json \
  --device mps --output /path/to/new-class-specific-shift.json
```

The [evidence JSON](assets/cifar100-class-specific-shift.json) records the
frozen rules, source hashes, admission counts, and temperature comparisons
for clean CIFAR-100 and all 75 corruption slices.
