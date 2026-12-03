# Class-specific SDM on the archived 20-epoch classifiers

The shared SDM rule admitted nothing on Fashion-MNIST and EMNIST Balanced.
With 100 calibration labels per class, class-specific rules admitted 1,496
Fashion-MNIST predictions with zero observed errors and 2,060 EMNIST
predictions with one error. Those counts cover 14.96% and 10.96% of the
respective official test sets. At the same held-out count in every predicted
class, temperature softmax made zero and nine errors, respectively.

| Test dataset | Calibration labels per class | Classes with a rule | Shared SDM errors / admitted | Class-specific SDM errors / admitted | Temperature errors at the same test counts | Frozen class-matched temperature errors / admitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 25 | 4 of 10 | 0 / 6,069 | 0 / 3,286 | 0 | 0 / 3,423 |
| MNIST | 100 | 10 of 10 | 0 / 4,981 | 0 / 5,722 | 0 | 0 / 5,584 |
| Fashion-MNIST | 25 | 1 of 10 | 0 / 0 | 0 / 732 | 0 | 0 / 825 |
| Fashion-MNIST | 100 | 3 of 10 | 0 / 0 | 0 / 1,496 | 0 | 0 / 1,384 |
| KMNIST | 25 | 4 of 10 | 0 / 3,314 | 0 / 1,944 | 0 | 2 / 2,855 |
| KMNIST | 100 | 9 of 10 | 2 / 3,992 | 2 / 4,519 | 3 | 3 / 5,568 |
| EMNIST Balanced | 25 | 5 of 47 | 0 / 0 | 0 / 1,393 | 3 | 3 / 1,496 |
| EMNIST Balanced | 100 | 11 of 47 | 0 / 0 | 1 / 2,060 | 9 | 12 / 2,137 |

Fashion-MNIST's recovered coverage was concentrated in Trouser, Sandal,
and Ankle boot, with only Trouser supported at the smaller budget. Across
all eight exact-count comparisons, class-specific SDM made fewer errors in
three and tied in five. The per-class temperature rules matched all SDM
admission counts on calibration, and the resulting test counts differed.
The [calibration-redraw study](archived-calibration-redraws.md) tests how
this recovery varies with the labeled examples.

The [original archived report](archived-matched-coverage.md) contains the
separately fitted global temperature rules. At 100 labels per class, those
rules admitted 9,805 Fashion-MNIST predictions at 96.03% observed precision
and 16,884 EMNIST predictions at 94.56%. This shows the coverage tradeoff
when each rule uses its own operating point.

## Protocol and reproduction

Use the four archived seed-42 ConvNeXt-Tiny checkpoints, each trained for
20 epochs, the original reference banks, and the original nested
calibration sets. Each class uses the first positive similarity cutoff
where the original 95% lower-tail criterion passes with at least 20
retained calibration examples of that true class. The rule is applied to
predictions for that class. The support setting follows the
[calibration-draw recovery study](calibration-rule-recovery.md).

The frozen matches are fitted using calibration scores. The exact-count
diagnostic ranks test predictions within the predicted class and uses test
labels to count errors. The comparisons cover one checkpoint and one
calibration split per dataset and budget.

```bash
python scripts/audit_archived_selection.py \
  --campaign /path/to/2026-10-19 --data /path/to/official-datasets \
  --verified-archive docs/assets/archived-matched-coverage.json \
  --output /path/to/new-archived-class-specific-selection.json
```

The audit reproduces the [original archived results](assets/archived-matched-coverage.json)
before emitting the [class-specific evidence](assets/archived-class-specific-selection.json).
The evidence includes the frozen class rules and both temperature controls
for each dataset and budget.
