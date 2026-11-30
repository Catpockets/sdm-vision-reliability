# SDM sensitivity to calibration subset and label budget

SDM made fewer errors than temperature softmax in all **133 nonempty**
comparisons at matched test coverage and predicted-class mix. SDM admitted
predictions in 133 of the 180 calibration redraws. Increasing the number of
labels generally made an SDM rule more likely to form in these pools.

| Official test set | Labels per class | Nonempty SDM draws | SDM admissions in nonempty draws | Fewer SDM errors per matched draw | Global temperature reached 95% test precision on empty SDM draws |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 25 | 16 / 30 | 3,218–5,345 | 2–3 | 14 / 14 |
| CIFAR-10 | 50 | 23 / 30 | 3,438–5,501 | 2–5 | 7 / 7 |
| CIFAR-10 | 75 | 24 / 30 | 3,520–4,682 | 2–3 | 6 / 6 |
| In-distribution SVHN | 25 | 15 / 30 | 1,141–6,900 | 3–8 | 11 / 15 |
| In-distribution SVHN | 50 | 25 / 30 | 1,013–7,090 | 1–10 | 3 / 5 |
| In-distribution SVHN | 75 | 30 / 30 | 1,289–7,842 | 2–10 | — |

Rule availability could move in either direction for an individual nested
subset. On CIFAR-10, moving from 50 to 75 labels per class created seven rules
and removed six. The single full pool at 100 labels per class produced a rule
for each dataset, with 4,055 CIFAR-10 and 3,442 SVHN admissions.

The global temperature rule admitted predictions in all 47 redraws with an
empty SDM rule. Its held-out precision reached 95% in all 27 such CIFAR-10
redraws and 14 of 20 on SVHN. Its cutoff was fitted on calibration at 95%
observed precision with at least 100 admissions and defines a different
operating point from the exact test-count comparison.

The [class-specific follow-up](calibration-rule-recovery.md) traces the failed rules and measures how much coverage a separate cutoff for each class recovered.

## Protocol

For each one-epoch seed-42 ConvNeXt checkpoint, draw 25 examples without
replacement from each true class in the fixed pool of 100 calibration examples
per class. Use NumPy's default generator with seeds 0 through 29. Within each
seed and class, shuffle the remaining examples and use the first 25 or 50 to
extend that same subset to 50 or 75 labels per class. Refit SDM and temperature
at each budget while keeping the checkpoint, reference embeddings and official
test predictions fixed. The nested draws overlap and share the same training
seed and test set. The experiment measures sensitivity within these pools.

The exact-count diagnostic takes the highest temperature scores up to the SDM
admission count inside each predicted class. Test labels enter only when
counting errors. The diagnostic had no boundary ties that changed the attainable
error count. The report also includes the results for temperature thresholds
that matched SDM class counts on calibration and for the global temperature rule.
Empty draws have no exact-count error comparison.

## Reproduce

Use the newer exports described in the [notebook guide](dataset-reliability-notebooks.md#saved-results-and-provenance).
The script first reproduces the original 25- and 100-label admission masks and
counts, then runs all 180 redraws on CPU. The [JSON results](assets/calibration-draw-sensitivity.json)
include each redraw's seed, a hash of its calibration membership, and the
source artifact hashes.

```bash
python scripts/audit_calibration_draws.py \
  --cifar10 /path/to/cifar10/benchmark --svhn /path/to/svhn/benchmark \
  --data /path/to/cache/datasets --output /path/to/new-draw-results.json
```
