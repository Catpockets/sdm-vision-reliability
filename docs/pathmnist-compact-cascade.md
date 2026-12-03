# Compact PathMNIST model and two-stage triage

## Results

The compact ResNet-18 had higher held-out accuracy than the corresponding
standard ResNet-18 in all three same-seed pairs. Both models trained on the
same 6,750 source patches for 16 epochs. The compact model had 701,337
parameters and the standard model had 11,173,449.

| Training seed | Compact alone | Standard alone |
| ---: | ---: | ---: |
| 42 | 80.22% | 76.59% |
| 43 | 75.40% | 75.22% |
| 44 | 79.52% | 78.48% |

Using local SDM to send rejected patches to the standard model avoided
430–1,414 standard-model calls per 6,505 patches (6.61–21.74%).
The cascade stayed within two correct classifications of standard-only
in all 36 same-seed fits. Compact-only returned 10–236 more correct
classifications than the SDM cascade in every same-seed fit and required zero
standard-model calls. Across all nine model pairs, including cross-seed
pairings, the local SDM cascade beat compact-only in 24 of 108 fits and lost in 84.

At identical held-out admission counts within every predicted class, the
SDM cascade beat the retrospective temperature cascade in 13 of 108 fits,
tied in 94, and lost in one. The retrospective control uses the held-out
score distribution to match the budget. The calibration-frozen temperature
control is also in the export. Both cascades run the compact model on every
patch. These are call counts from saved decisions. Timing and batching were
outside this replay.

## Reproduce

Use the standard-width 750-per-class outputs from the
[backbone sensitivity experiment](pathmnist-backbone-sensitivity.md).
Train the compact variants in the same run root using the same
[MedMNIST v2 archive](https://zenodo.org/records/10519652).

```bash
archive=/path/to/pathmnist.npz
runs=/path/to/run-root
for seed in 42 43 44; do
  python scripts/evaluate_pathmnist_recalibration.py \
    --data "$archive" --device mps --train-per-class 750 --train-seed "$seed" \
    --backbone compact --output "$runs/compact-b750-s${seed}" || exit
done
python scripts/evaluate_pathmnist_cascade.py --runs "$runs" --output /path/to/fresh-replay
```

The replay uses the compact model's frozen local SDM and calibration-matched
temperature decisions, plus the retrospective temperature control. It joins the
six models' saved predictions by patch ID, checks their shared split and labels,
and counts which standard-only errors the compact stage adds or removes. Each
model pair uses six source-calibrated and six target-calibrated policy fits. All
fits share one held-out center and reuse the same patches.

The [342-row result table](assets/pathmnist/compact-cascade.csv) includes
standalone baselines, compact invocations and acceptances, standard-model calls,
and the accuracy change against each standalone model. The [input receipt](assets/pathmnist/compact-cascade-inputs.json)
identifies the split manifests, training reports, and decision files used.

The [single-request latency benchmark](pathmnist-single-request-latency.md)
runs the actual models and compares all four paths from raw patch to prediction.
