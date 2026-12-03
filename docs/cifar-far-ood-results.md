# Frozen CIFAR models on the full SVHN test set

We evaluated the completed seed-42 CIFAR-100 checkpoints on all 26,032 SVHN
test images. Calibration used the original CIFAR training-derived splits.
The evaluator froze the policies before loading the evaluation data and
replayed 16 training examples per backbone to verify the checkpoint and
representation artifacts. ResNet uses the 2,500-image CIFAR validation split
as its ID reference. ConvNeXt uses the 10,000-image official CIFAR test split.

## Frozen admission and score ranking

Each table row reports the fraction of all SVHN patches admitted by the
calibration-frozen rule and the confidence score's ID-versus-SVHN AUROC.
The ResNet rows show fine-label predictions. Its coarse-label results and
the two learned SDM gate variants are included in the full report.

| Model and calibration | Method | Clean CIFAR admitted | SVHN admitted | ID/SVHN AUROC |
| --- | --- | ---: | ---: | ---: |
| ResNet-18 fine 100 | Raw softmax | 1,259 / 2,500 | 2,233 / 26,032 (8.58%) | .807 |
| ResNet-18 fine 100 | Temperature | 1,314 / 2,500 | 2,058 / 26,032 (7.91%) | .826 |
| ResNet-18 fine 100 | Learned SDM | 0 / 2,500 | 0 / 26,032 | .682 |
| ConvNeXt, 25 labels/class | Raw softmax | 8,499 / 10,000 | 9,468 / 26,032 (36.37%) | .808 |
| ConvNeXt, 25 labels/class | Temperature | 8,509 / 10,000 | 9,807 / 26,032 (37.67%) | .809 |
| ConvNeXt, 25 labels/class | Identity SDM | 0 / 10,000 | 0 / 26,032 | .806 |
| ConvNeXt, 100 labels/class | Raw softmax | 8,474 / 10,000 | 9,321 / 26,032 (35.81%) | .808 |
| ConvNeXt, 100 labels/class | Temperature | 8,488 / 10,000 | 9,655 / 26,032 (37.09%) | .809 |
| ConvNeXt, 100 labels/class | Identity SDM | 0 / 10,000 | 0 / 26,032 | .897 |

ConvNeXt's larger SDM track improved discrimination against SVHN. Its
frozen SDM gates admitted nothing on either population. The learned
ResNet SDM gates also admitted nothing, and their ranking AUROC was lower
than temperature scaling for both label spaces. The two models use
different ID references and SDM estimators, so these are within-backbone
comparisons. A [class-specific follow-up](cifar100-class-specific-svhn.md)
measures false admissions after recovering nonzero clean CIFAR coverage.

## Ranking at the same clean coverage

At 25% clean CIFAR coverage, both ConvNeXt SDM scores admitted 2 of 26,032 SVHN
images. The corresponding temperature scores admitted 1,846 and 1,851.
For the fine-label ResNet, the direction reversed with 242 SVHN admissions for
SDM and 45 for temperature at the same 25% clean coverage.

These diagnostic cutoffs use the ID evaluation scores. The report includes
both the closest attainable whole-score-group cutoff and the expected OOD
count when a uniformly random fraction of the boundary tie group is accepted
to reach the requested ID budget in expectation. Some SDM operating points
have large ties. The 25% comparisons above are attainable without splitting ties.
SVHN digit labels were retained for audit. SVHN has no CIFAR classification
accuracy in the evaluation.

## Reproduce and audit

Use the completed benchmark checkpoints and prepared data described in the
[matched evaluation protocol](matched-shift-evaluation.md). Run the evaluator
once per backbone with `--mode benchmark --skip-corruptions`, then run:

```bash
python scripts/audit_cifar_far_ood.py \
  --resnet /path/to/resnet-evaluation --convnext /path/to/convnext-evaluation \
  --output /path/to/new-summary.json
```

The audit independently recomputes AUROC with half credit for tied pairs,
checks admission counts against the masks, and records hashes of both frozen
receipts and their per-image exports. See the [14-policy report](assets/cifar-far-ood/summary.json).
These results cover one SVHN split and two fixed checkpoints.
