# Does labeled target-center calibration help on PathMNIST?

In this run, changing calibration centers left class-specific SDM coverage near 7%.
The rule admitted 429–450 of 6,505 held-out patches with zero observed errors in
each fit. Temperature scaling also recorded zero errors when its confidence ranking
was evaluated retrospectively at the same predicted-class admission counts, allowing
for ties. The SDM gate provided a calibration-frozen way to select this narrow cohort.

## Results

The frozen ResNet-18 classified 4,415 of 6,505 held-out second-center patches
correctly at full coverage (67.87%). The ranges below span three calibration
draws and two label budgets. Precision is accuracy on admitted patches.

| Policy | Source-center coverage | Source-center precision | Target-center coverage | Target-center precision |
| --- | ---: | ---: | ---: | ---: |
| Global temperature cutoff | 34.97–40.22% | 89.03–91.21% | 0% | — |
| Shared SDM cutoff | 0% | — | 0% | — |
| Class-specific SDM cutoff | 6.61–6.92% | 100% observed | 6.59–6.83% | 100% observed |
| Temperature matched on calibration | 11.91–12.77% | 92.35–99.74% | 4.84–8.18% | 99.81–100% |
| Temperature matched retrospectively on held-out inputs | 6.61–6.90% | 100% observed | 6.59–6.83% | 100% observed |

Global raw softmax also admitted zero patches after target-center calibration.
The two global confidence rules required at least 100 calibration admissions at
95% observed precision. The local SDM minimum was 10 retained true-class
calibration examples. The methods therefore impose different support constraints.

Predicted class 1 accounted for at least 98% of source-calibrated SDM admissions
and all target-calibrated SDM admissions. No shared SDM cutoff met the calibration
criterion on any draw. The retrospective temperature control matched the SDM budget
in 10 of 12 comparisons and was one patch short in the other two because it keeps
confidence ties intact. This control uses the held-out score distribution, so it
estimates ranking at comparable coverage and has no role as a frozen serving policy.

## Reproduce the run

Install the repository training dependencies and download the 28-pixel archive from the
[MedMNIST v2 release](https://zenodo.org/records/10519652).

```bash
python scripts/evaluate_pathmnist_recalibration.py \
  --data /path/to/pathmnist.npz --output /path/to/fresh-results --device mps
```

## Protocol and evidence

One ResNet-18 with a CIFAR stem was trained for 16 epochs on 250 public PathMNIST
training patches per class. The training patches also formed the SDM neighbor bank.
Source calibration came from the official validation split. Target calibration came
from a pool of 675 patches reserved from the official second-center split. Each
calibration origin supplied the same budget of 25 or 50 labels per class, nested
within each draw. Both origins were scored on the same remaining 6,505 patches.
Exact pixel screening against the training set and both calibration pools found no
matches. [MedMNIST v2 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852451/)

These results describe one training seed, one target center, and overlapping
calibration draws. The per-fit Wilson intervals in the export are patch-level
descriptions. Slide-level clustering is outside this patch-level analysis.

See all 72 aggregate rows in the [run export](assets/pathmnist/selective.csv),
including the three individual draws and the raw softmax baseline. The
[runner](../scripts/evaluate_pathmnist_recalibration.py) also emits per-class and
per-patch decisions, frozen policies, and a split manifest for independent checks.

| Recorded input or artifact | SHA-256 |
| --- | --- |
| Official 28-pixel archive | `81823f52dc622e69db2db4c72f8e8e617938dd6864d3c1f23d4e49724a28ea72` |
| Final checkpoint | `a661f4699e527b7321a979698b22cd820a65d7e552b7f348ee7d89c7347b8a64` |
| Split manifest | `439bb00df969fd71c0a9deb01db83d82c4f42baca9f6ab77b9b3f5225519d443` |

The [training sensitivity follow-up](pathmnist-backbone-sensitivity.md) repeats this protocol across three training seeds and two training budgets.
