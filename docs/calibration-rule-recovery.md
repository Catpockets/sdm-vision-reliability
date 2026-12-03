# Why shared SDM rules failed and what class-specific rules recovered

The [calibration-subset study](calibration-draw-sensitivity.md) found 47 failed
shared SDM rules. In **40 of 47** draws, every class passed the lower-tail
score requirement at some cutoff, but no cutoff worked for all ten classes
at once. In the remaining seven, at least one class never passed. Those
classes were cat or dog on CIFAR-10 and the digits 2, 4, or 5 on SVHN.

## Held-out recovery

| Official test set | Labels per class | Failed shared rules | Every class could pass individually | Class-specific draws with admissions | Class-specific test coverage when nonempty |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 25 | 14 | 12 | 14 | 6.61–28.74% |
| CIFAR-10 | 50 | 7 | 7 | 7 | 34.05–47.52% |
| CIFAR-10 | 75 | 6 | 6 | 6 | 47.26–50.21% |
| In-distribution SVHN | 25 | 15 | 10 | 9 | 4.26–8.27% |
| In-distribution SVHN | 50 | 5 | 5 | 5 | 6.97–31.57% |

Class-specific SDM admitted predictions in **41 of 47** failed draws. Each
nonempty draw reached at least 95% observed precision on test, with a lowest
precision of 99.55%. Four SVHN draws reached that target with SDM when the
separately fitted global temperature rule fell below it. The global
rule reached 95% precision in 41 draws and covered at least 93.92% in every
draw. Class-specific SDM covered at most 50.21%.

At the exact class-specific SDM admission count in every predicted class,
temperature softmax made more errors in 32 draws, the same number in seven,
and fewer in two. Both temperature wins came from the 25-label CIFAR-10
budget. The matched comparison uses the test scores to rank predictions and
uses test labels only to count errors.

## Protocol and reproduction

For each failed draw, scan the same positive similarity cutoffs used by the
shared SDM fit. Record the maximum number of classes that pass together and
whether a class never passes. For the class-specific rule, freeze each
class's lowest passing cutoff with at least 20 retained calibration examples
of that true class. A test prediction is eligible only for its predicted
class's rule. Each rule uses the original empirical 95% lower-tail score
criterion. The 20-example support minimum applies only to the class-specific
rules. These overlapping draws share a fixed calibration pool and training
seed per dataset.

Run the [redraw audit](calibration-draw-sensitivity.md#reproduce) with
`--diagnose-rules`. The [JSON results](assets/calibration-rule-recovery.json)
contain the per-draw failure diagnostic, fitted class-specific rules, and
held-out counts. The flag uses the same saved CPU replay inputs and reproduces
both original SDM masks before processing redraws.
