# Class-specific CIFAR-100 admission on SVHN far-OOD

With 100 clean calibration labels per class, the class-specific ConvNeXt
SDM rule admitted 3,889 of 10,000 clean CIFAR-100 predictions with 11 errors.
It falsely admitted 32 of 26,032 SVHN images (0.12%). Temperature thresholds
matched to the SDM admission counts on calibration admitted 3,858 clean
predictions with 51 errors and falsely admitted 733 SVHN images (2.82%).

| Labels per class | Calibration-frozen policy | Clean correct / admitted | SVHN false admissions |
| ---: | --- | ---: | ---: |
| 25 | Shared SDM | 0 / 0 | 0 |
| 25 | Class-specific SDM | 274 / 274 | 0 |
| 25 | Class-matched temperature | 298 / 301 | 0 |
| 25 | Global temperature | 8,089 / 8,509 | 9,807 |
| 100 | Shared SDM | 0 / 0 | 0 |
| 100 | Class-specific SDM | 3,878 / 3,889 | 32 |
| 100 | Class-matched temperature | 3,807 / 3,858 | 733 |
| 100 | Global temperature | 8,073 / 8,488 | 9,655 |

Of the 32 enlarged-track SDM false admissions, 31 were assigned the
CIFAR class Worm and one was assigned Wardrobe. SVHN digit labels verify
test ordering. Every SVHN admission is a false admission for the CIFAR
task.

## Diagnostic at matched clean test counts

A separate calculation sets a score cutoff within each predicted class
to match the class-specific SDM admission count on clean CIFAR test.
The same cutoff applies to SVHN. At a tied boundary, the same fraction
of tied scores is accepted in expectation on both populations.

| Labels per class | Clean count per policy | SDM score expected SVHN admissions | Temperature score expected SVHN admissions |
| ---: | ---: | ---: | ---: |
| 25 | 274 | 0 | 0 |
| 100 | 3,889 | 26 | 627 |

This is a ranking diagnostic with clean test-derived cutoffs. The
calibration-frozen results above use the original clean calibration rules.
The comparison covers one seed-42 checkpoint and one far-OOD dataset.
The [Fashion-MNIST follow-up](cifar100-class-specific-fashion-ood.md)
tests the same frozen rules on a second out-of-distribution dataset.

## Reproduce

Supply the [verified corruption receipts](cifar-convnext-complete-grid.md),
the [original far-OOD report](assets/cifar-far-ood/summary.json) and the
[class-specific report](assets/cifar100-class-specific-shift.json). The audit
verifies both official test orders and reproduces the original clean
admission counts.

```bash
python scripts/audit_cifar_class_ood.py \
  --run /path/to/convnext-benchmark --data /path/to/prepared-data \
  --convnext /path/to/first-receipt /path/to/remainder-receipt \
  --verified-grid docs/assets/cifar-convnext-complete-grid.json \
  --verified-ood docs/assets/cifar-far-ood/summary.json \
  --class-shift docs/assets/cifar100-class-specific-shift.json \
  --device mps --output /path/to/new-class-specific-svhn.json
```

The [evidence JSON](assets/cifar100-class-specific-svhn.json) records both
budgets, source hashes, clean counts, false admissions by predicted class,
and the matched-count diagnostics.
