# PathMNIST calibration across training seeds and budgets

## Results

Class-specific SDM made fewer held-out errors than retrospectively matched
temperature scoring in 46 of 68 nonempty fits with exactly the same admission
counts in every predicted class. It tied in 16 and made more errors in six.
All six losses used target-center calibration. Two other fits had a one-patch
budget difference because of tied scores, and two fits admitted nothing.
The retrospective control measures ranking at a fixed budget using held-out
confidence scores. The calibration-frozen temperature policies are also in the export.

Training on 750 patches per class increased full-coverage accuracy for every
seed and increased the coverage available to local SDM. The class-specific
rule exceeded 95% observed held-out precision in all 70 nonempty fits.
The shared SDM gate admitted nothing in all 72 fits. Global temperature
scaling trained on the target center admitted patches in five of 36 fits
and fell below 95% held-out precision in each of those five.

| Training patches per class | Backbone accuracy across seeds | Calibration center | Nonempty fits | Local SDM coverage | Local SDM precision |
| ---: | ---: | --- | ---: | ---: | ---: |
| 250 | 67.87–72.18% | Source | 18/18 | 0.48–9.61% | 99.04–100% |
| 250 | 67.87–72.18% | Target | 17/18 | 4.37–9.90% | 98.29–100% |
| 750 | 75.22–78.48% | Source | 18/18 | 7.44–15.85% | 96.45–99.76% |
| 750 | 75.22–78.48% | Target | 17/18 | 6.66–24.49% | 96.16–100% |

Switching from source to target calibration widened local SDM coverage in 21
of 36 paired fits and narrowed it in 15. At the larger training budget,
admissions spanned at most five of the nine predicted classes, and one target
fit still admitted nothing. The fits share held-out patches and overlap in
calibration examples. These counts describe the observed sensitivity to
model training and calibration on one dataset and target center.

## Protocol

This extends the [equal-budget center calibration experiment](pathmnist-center-calibration.md)
to three ResNet-18 training seeds (42, 43 and 44) at each of two training budgets
(250 or 750 source patches per class). For each seed the larger training set contains
the smaller one. Every model sees the same 2,250 reference patches when scoring
SDM, with embeddings computed by that model. The six models use identical
calibration patch IDs for every origin, draw and budget, and are evaluated on
the same 6,505 second-center patches.

Training runs for 16 epochs in both arms. The larger arm sees more distinct
patches and takes more optimizer steps. Each calibration pool stays balanced
and contributes nested budgets of 25 and 50 labels per class.
The two centers, three calibration draws, and two calibration budgets give
12 calibration fits per backbone. All comparisons reuse the same test cohort.

## Reproduce the runs

Install the repository training dependencies and download the 28-pixel
`pathmnist.npz` from the [MedMNIST v2 release](https://zenodo.org/records/10519652).

```bash
archive=/path/to/pathmnist.npz
for budget in 250 750; do
  for seed in 42 43 44; do
    python scripts/evaluate_pathmnist_recalibration.py \
      --data "$archive" --device mps \
      --train-per-class "$budget" --train-seed "$seed" \
      --output "pathmnist-b${budget}-s${seed}" || exit
  done
done
```

See the [model summaries](assets/pathmnist/backbone-models.csv) and [all policy
measurements](assets/pathmnist/backbone-sensitivity.csv). Each runner output
also includes frozen thresholds, held-out predictions, and per-class admission
counts. Each model summary includes the data, checkpoint, and split hashes.

The [compact-model cascade experiment](pathmnist-compact-cascade.md) uses the
750-per-class standard models as the second stage.
