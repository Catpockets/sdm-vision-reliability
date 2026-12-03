# ConvNeXt calibration and risk–coverage on CIFAR-100-C

Enlarged SDM had a score cutoff with at least 95% observed test precision
and 100 admissions in **71 of 75** corruption slices. Its calibration-frozen
rule admitted zero predictions across the same grid. The score ranking
identified small high-precision subsets under shift, while the rule fitted
on clean calibration data did not select those subsets.
A [follow-up replay](cifar100-class-specific-shift.md) evaluates rules fitted
separately for each class using the same clean calibration data.

| Calibration labels per class | Score | Clean coverage at 95% | Clean ECE | Corruption slices with any 95% coverage | Slices with at least 100 admissions at 95% |
|---:|---|---:|---:|---:|---:|
| 25 | Raw softmax | 85.13% | 5.96% | 65 / 75 | 34 / 75 |
| 25 | Temperature | 85.34% | 3.36% | 64 / 75 | 36 / 75 |
| 25 | Identity SDM | 62.00% | 47.00% | 75 / 75 | 70 / 75 |
| 100 | Raw softmax | 85.13% | 5.96% | 65 / 75 | 34 / 75 |
| 100 | Temperature | 85.32% | 3.45% | 64 / 75 | 36 / 75 |
| 100 | Identity SDM | 84.26% | 34.34% | 75 / 75 | 71 / 75 |

All methods share the same ConvNeXt predictions. Full-coverage accuracy was
88.45% on clean CIFAR-100 and 12.10% under severity-five Gaussian noise.
At that severity, the 100-label SDM ranking reached 95% precision on up to
184 images retrospectively. Temperature had no such cutoff. The frozen
temperature rule admitted 3,547 images at 16.89% precision.

![Risk–coverage curves for clean CIFAR-100 and Gaussian noise at severities one, three, and five](assets/cifar100-risk-coverage.png)

The figure shows the enlarged calibration track, starting at the first
whole-score group with at least 100 admissions. Vertical scales vary by
panel. Each score tie enters together. Coverage at 95% is the largest
attainable coverage with at least 95% observed precision, calculated using
held-out labels as a ranking diagnostic. The frozen counts come from
rules fitted using clean calibration data alone. All 75 slices reuse the
same 10,000 official test images and the same seed-42 checkpoint.

ECE compares confidence and observed accuracy in 15 equal-width bins
covering [0, 1]. An error at confidence one and a correct prediction at
confidence zero both count toward the diagnostic. The table reports clean
ECE and the [complete JSON](assets/cifar100-risk-coverage.json) reports ECE,
full-coverage accuracy counts, frozen admissions, grouped AURC, and coverage
at 95% for all 456 policy and condition pairs.

## Reproduce

Start with both completed ConvNeXt receipts from the
[full grid](cifar-convnext-complete-grid.md). The command rebuilds the existing
published grid and verifies the test labels and artifacts before producing
the new metrics and figure.

```bash
MPLBACKEND=Agg python scripts/audit_cifar_risk_coverage.py \
  --convnext /path/to/convnext-first /path/to/convnext-remainder \
  --cifar-test /path/to/cifar-100-python/test \
  --verified-grid docs/assets/cifar-convnext-complete-grid.json \
  --output /path/to/new-report.json --plot /path/to/new-figure.png
```
