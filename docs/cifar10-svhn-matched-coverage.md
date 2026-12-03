# Coverage-matched CIFAR-10 and SVHN selection

Both methods use the same predictions from the [one-epoch ConvNeXt-Tiny runs](cifar10-svhn-one-epoch.md).
The original frozen softmax and SDM policies operated at very different
coverages. Here we compare SDM with temperature softmax using the same
admission budget in each predicted class, in two ways.

## Results

| Test dataset | Calibration labels per class | Frozen SDM errors / admitted | Temperature errors at the exact SDM test count | Frozen matched temperature errors / admitted |
|---|---:|---:|---:|---:|
| CIFAR-10 | 25 | 2 / 3,476 | 4 | 5 / 3,979 |
| CIFAR-10 | 100 | 2 / 4,055 | 4 | 5 / 4,203 |
| SVHN | 25 | 5 / 2,127 | 12 | 11 / 3,067 |
| SVHN | 100 | 9 / 3,442 | 16 | 15 / 4,030 |

**Exact test count.** Within each predicted class, take as many of the
highest-confidence temperature predictions as the frozen SDM rule admitted on
the official test split. Test labels enter only when counting errors. Any
partially selected score tie contributes its expected error count over uniform
tie-breaking and the full attainable error range. None of these comparisons
had a partial tie. SDM selected two fewer errors on CIFAR-10 and seven fewer
on SVHN at each calibration budget. These are small absolute differences from
one training seed. The test-count comparison is a retrospective ranking check.

**Calibration-frozen count match.** For each predicted class, record how many
calibration examples the fitted SDM rule admitted and choose the closest
attainable temperature threshold, keeping score ties whole. Both methods
matched every class count on calibration in all four comparisons. On the
held-out test sets, the frozen temperature thresholds admitted 148–940 more
predictions than SDM. Matching calibration budgets therefore produced
operating points with different realized test coverage.

The [archived 20-epoch comparisons](archived-matched-coverage.md) apply the same protocol to MNIST, Fashion-MNIST, KMNIST, and EMNIST Balanced.

The [calibration redraw study](calibration-draw-sensitivity.md) measures how often each checkpoint forms a rule as different 25-, 50-, and 75-label subsets are selected.

## Reproduce

Run the [one-epoch audit](cifar10-svhn-one-epoch.md#reproduce) with
`--match-coverage` and a fresh output path. This option replays the SDM rules
and verifies the original admissions before comparing policies. It uses the
saved calibration signals when present and otherwise reruns the calibration
search on the recorded backend. The [machine-readable results](assets/cifar10-svhn-matched-coverage.json)
include the thresholds, calibration and test counts by predicted class, and
source artifact hashes.
