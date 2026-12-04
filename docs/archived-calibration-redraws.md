# Calibration-draw stability on Fashion-MNIST and EMNIST

Class-specific SDM recovered admissions in all 90 Fashion-MNIST redraws and
87 of 90 EMNIST Balanced redraws. Every nonempty rule reached at least
95% observed precision. The shared rule admitted zero predictions in all
180 redraws.

| Test dataset | Labels per class | Nonempty draws | Test admissions, min / median / max | Class-specific SDM fewer errors / ties / more errors at matched counts |
| --- | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 25 | 30 / 30 | 669 / 826.5 / 1,662 | 0 / 30 / 0 |
| Fashion-MNIST | 50 | 30 / 30 | 763 / 1,230 / 3,404 | 2 / 28 / 0 |
| Fashion-MNIST | 75 | 30 / 30 | 1,129 / 1,204 / 1,916 | 5 / 25 / 0 |
| EMNIST Balanced | 25 | 27 / 30 | 0 / 359 / 1,800 | 6 / 21 / 0 |
| EMNIST Balanced | 50 | 30 / 30 | 461 / 1,136.5 / 3,801 | 19 / 11 / 0 |
| EMNIST Balanced | 75 | 30 / 30 | 992 / 1,860.5 / 3,560 | 26 / 4 / 0 |

Fashion-MNIST had zero admitted errors across all redraws. EMNIST's
lowest precision among nonempty draws was 99.82%. At the exact admission
count in every predicted class, class-specific SDM made fewer errors
than temperature's expected count in 58 comparisons and tied in 119.

Increasing from 50 to 75 labels reduced admissions in 10 Fashion-MNIST
draws and 11 EMNIST draws. Fashion-MNIST's Trouser rule survived every
draw at every budget. Ankle boot was supported in five, 25, and 30 draws
at 25, 50, and 75 labels per class. At 75 labels five EMNIST classes
were supported across all 30 draws. The recovered coverage still
varied by class and calibration membership.

## Protocol

Use the 100-label-per-class pools from the [archived 20-epoch runs](archived-class-specific-selection.md).
For each of 30 seeds, draw nested subsets of 25, 50, and 75 true-class
labels using the [previous redraw protocol](calibration-draw-sensitivity.md).
Rebuild the distance CDFs, SDM gates and temperature fit within each
calibration subset. The class-specific rule retains the 20-example
support minimum and the original lower-tail criterion. Apply each frozen
rule to the unchanged official test set.

The exact-count temperature control selects by test score at the same
admission count in every predicted class. It uses test labels to count
errors and assigns fractional expected errors at partially used score ties.
Draws overlap and share one checkpoint, one calibration pool and one
test set per dataset.

## Reproduce

The audit verifies the saved source hashes and replays the original shared
and class-specific operating points before fitting the redraws. It
rebuilds legacy calibration neighbors on the recorded MPS backend.

```bash
python scripts/audit_archived_calibration_draws.py \
  --campaign /path/to/2026-10-19 \
  --verified-archive docs/assets/archived-matched-coverage.json \
  --verified-local docs/assets/archived-class-specific-selection.json \
  --output /path/to/new-archived-calibration-redraws.json
```

The [evidence JSON](assets/archived-calibration-redraws.json) records the
draw seeds, calibration membership hashes, supported classes and test
admissions for each comparison.
