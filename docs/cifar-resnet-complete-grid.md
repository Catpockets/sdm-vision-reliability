# ResNet-18 across the full CIFAR-100-C grid

## Results

The frozen fine-label temperature gate admitted images in every slice
and reached at least 95% observed precision in two of 75. Those two
slices were severity-one brightness and defocus blur. The frozen raw
softmax gate reached 95% in five slices. The learned SDM gates admitted
zero images across the entire grid.

| Label space | Frozen rule | Slices with admissions | Slices at or above 95% observed precision |
| --- | --- | ---: | ---: |
| 100 fine labels | Raw softmax | 75 / 75 | 5 |
| 100 fine labels | Temperature | 75 / 75 | 2 |
| 100 fine labels | Learned SDM, either gate | 0 / 75 | 0 |
| 20 coarse labels | Raw softmax | 75 / 75 | 0 |
| 20 coarse labels | Temperature | 75 / 75 | 0 |
| 20 coarse labels | Learned SDM, either gate | 0 / 75 | 0 |

Relative to the frozen raw rule, fine-label temperature admitted more
wrong predictions in 63 slices, fewer in 11, and the same number in one.
For coarse labels, temperature admitted fewer wrong predictions in all
75 slices. The two rules use different cutoff values and admission counts.
The table describes their operational behavior under shift.

At severity-five Gaussian noise, the fine-label temperature gate classified
261 of 4,428 admitted predictions correctly (5.89%). The coarse-label gate
classified 1,018 of 6,695 admitted predictions correctly (15.21%). In the
ranking analysis, learned SDM had lower grouped AURC than temperature in
5 of 75 fine-label slices and 9 of 75 coarse-label slices. The learned
adaptor can change the predictions as well as their scores.

## Protocol

The seed-42 ResNet-18 checkpoint and its original calibration artifacts
were evaluated on all 10,000 official test images in each of 75
CIFAR-100-C slices. The completed three-family run contributes 15 slices.
The new run adds the other 60 under the same checkpoint, frozen rules,
score implementation, and source archive. The two runs' clean validation
and SVHN exports match byte for byte.

The report covers raw softmax, temperature scaling, and both learned SDM
admission variants for fine and coarse labels. The audit checks every test
index and label, then reconciles full and admitted correctness, tied-score
error AUROC, and grouped AURC from saved per-image data. The conditions
reuse the same CIFAR test images. The clean metrics from ResNet's
2,500-image validation set describe a separate population.

## Reproduce

Use the [matched evaluation protocol](matched-shift-evaluation.md) and the
same completed ResNet benchmark checkpoint in both runs.

```bash
python scripts/audit_cifar_corruption_grid.py \
  --resnet /path/to/first-resnet-run /path/to/remaining-resnet-run \
  --cifar-test /path/to/cifar-100-python/test --output /path/to/new-report.json
```

The [full 600-row report](assets/cifar-resnet-complete-grid.json) records
every condition, policy, and input hash. The [earlier 15-slice comparison](cifar-full-label-corruption-results.md)
contains matched results for both ResNet and ConvNeXt.
