# SDM vision reliability research write-up draft

**Preliminary analysis, December 3, 2026.** The original six-classifier
analysis is documented in the [October 20 snapshot](assets/clean-results-2026-10-20.json)
and [October 29 verification](assets/clean-results-2026-10-29.json). Section 3.7
adds five randomized CIFAR-100 class-subset experiments and tests whether selective
prediction can reduce inference cost in a two-stage cascade. Section 3.8
examines calibration transfer and serving on PathMNIST. Section 3.9 reports
the full CIFAR corruption grid and SVHN far-OOD evaluation. Section 3.12
examines class-specific recovery and calibration-draw stability on archived
checkpoints. The [analysis plan](experiment-design.md) records the evidence boundaries for each result.

## Abstract

We investigate whether similarity-distance-magnitude (SDM) confidence can support
useful selective prediction in multi-class vision. We compare a from-scratch
ResNet-18-style CIFAR-100 model with a pretrained ConvNeXt-Tiny family, evaluating
methods within each fixed checkpoint and label space. Calibration data fits
positive-temperature baselines and SDM estimators; evaluation reports probability
quality, error ranking, coverage and accuracy among admitted predictions.
Preliminary clean results show that temperature scaling reduces negative
log-likelihood and expected calibration error without changing top-1 predictions.
For CIFAR-100 ConvNeXt, larger SDM calibration support improves risk ranking but
neither calibration budget yields a qualifying shared 95% reliability region.
Class-specific rules recovered admissions in 177 of 180 archived Fashion-MNIST
and EMNIST calibration redraws. All nonempty redraws reached 95% observed
precision, with variable coverage. In five randomized
ten-class CIFAR-100 tasks, SDM reached 98.5–100% precision at 23.4–52.8% coverage
when it admitted predictions, and abstained on every image in one draw. At the same
fallback-call budget, a temperature-softmax cascade performed at least as well in
every retrospective comparison. Live inference showed a batched-throughput benefit,
while streaming latency depended on worker backlog and batching. In a separate
PathMNIST center-shift benchmark, class-specific SDM selected high-precision
subsets and target-center labels changed coverage in both directions. A compact
ResNet-18 handled the test patches more accurately than its same-seed cascades
and had the lowest tail latency in the batched high-rate runs. On CIFAR-100-C,
the original shared SDM gates admitted nothing. At 100 calibration labels per
class, class-specific ConvNeXt SDM achieved at least 95% observed precision
and 100 admissions in 63 of 75 slices. Precision fell below target in five
glass-blur slices. Enlarged ConvNeXt SDM scores
separated CIFAR from SVHN better than temperature scores. The learned ResNet
scores showed the opposite result.

## 1. Introduction

A classifier's ability to predict a label and its ability to identify trustworthy
predictions are different evaluation questions. A model can be accurate overall
while producing a subset of confident errors. Selective prediction makes that
tradeoff explicit: the model may answer some inputs and abstain on others. Its
utility depends on both accuracy among accepted predictions and the fraction of
inputs it accepts. A method that accepts nothing supplies no useful classification
coverage, even if it avoids confident errors.

Our research question is whether SDM confidence improves this reliability/coverage
tradeoff relative to raw softmax confidence and temperature scaling on the same
vision model. SDM incorporates representation-based similarity and distance
signals in addition to decision scores. We test two implementations separately:
a learned adaptor applied to ResNet representations and the identity-adaptor
formulation in the ConvNeXt notebooks. They are not interchangeable estimator
variants or a controlled adaptor ablation.

The evaluation includes clean classification, targeted corruptions, and a
PathMNIST center shift. The full matched corruption and far-OOD campaign is
described in Section 2.4. We use 95% accuracy on admitted
predictions as an empirical target. We do not assume that meeting that target on
calibration data guarantees it on a changed input distribution. Published-method
background and the project's reading references are maintained in the
[SDM reference](allen-schmaltz-sdm.md) and [upstream implementation notes](upstream-sdm.md);
a complete related-work synthesis remains outside these preliminary results.

## 2. Methods

### 2.1 Classifiers and data separation

We retain the existing source-notebook recipes. The ResNet-18-style model trains
from scratch on 32-pixel CIFAR-100 inputs for 30 epochs with backbone seed 42 and
batch size 128. It uses SGD with momentum 0.9, Nesterov updates, weight decay
0.0005 and a one-cycle schedule with maximum learning rate 0.1. The final epoch
is the evaluation checkpoint; validation does not select it. Its 512-dimensional
representations support the learned SDM fits.

ConvNeXt-Tiny starts from torchvision's fixed `IMAGENET1K_V1` weights. Its full
runs use seed 42, 20 epochs, batch size 128, AdamW at learning rate 0.0003,
weight decay 0.05, cosine scheduling and cross-entropy label smoothing 0.1.
Validation top-1 selects the checkpoint. CIFAR training uses stochastic crops,
horizontal flips, RandAugment and random erasing; evaluation resizes to 256 and
center-crops to 224 with ImageNet normalization. Additional datasets use their
own documented transforms, including RGB replication for grayscale images and
no digit/handwriting flips. These preprocessing and training differences prevent
attributing cross-backbone differences solely to uncertainty estimation.

| Experiment | Training/reference | Validation | Standard calibration | Enlarged calibration | Current clean evaluation |
| --- | ---: | ---: | ---: | ---: | --- |
| ResNet CIFAR-100 | 45,000 | 2,500 | 2,500 | Not run | 2,500 validation images |
| ConvNeXt CIFAR-100 | 37,500 | 2,500 | 2,500 | 10,000 | 10,000 official test images |
| MNIST / Fashion-MNIST / KMNIST, each | 58,750 | 250 | 250 | 1,000 | 10,000 official test images |
| EMNIST Balanced (47 classes) | 106,925 | 1,175 | 1,175 | 4,700 | 18,800 official test images |

Within each class, seed-42 permutations allocate disjoint validation and
calibration sets. The ConvNeXt standard calibration set is nested within its
enlarged set. Additional dataset notebooks reserve 25 validation and 100 enlarged
calibration examples per class, retaining all remaining training support. The
table separates the ten-class tasks from the 47-class EMNIST task. The two
backbones have different training support and clean evaluation populations, so
all method comparisons below remain within their own experiment blocks.

### 2.2 Confidence methods and admission rules

Raw softmax uses the maximum predicted class probability as confidence. Positive
temperature scaling divides logits by a scalar fitted using calibration NLL.
Temperature fitting does not use evaluation labels and preserves each image's
predicted fine class. ConvNeXt fits a separate temperature for each calibration
budget, using the same frozen backbone.

ConvNeXt uses the notebook-04 frozen identity-adaptor SDM implementation and
constructs its high-reliability region from each calibration set at alpha .95.
ResNet uses saved `reexpress-sdm` learned-adaptor artifacts, fitted with SDM seed 0
and 20 epochs for fine-100 and coarse-20 label spaces. The adaptor may change
predictions. The fine-100 and coarse-20 tasks have separate evaluation
results. Section 3.9 reports the completed matched corruption and far-OOD
evaluation for both checkpoints. The evaluator chooses attainable whole-score
thresholds on calibration, with minimum admissions of 1 for ResNet and 100
for ConvNeXt. The two learned ResNet SDM policies share the same central
probabilities and use different admission rules.

The later class-specific analysis replaces the shared similarity cutoff with
the first feasible positive cutoff for each true class, using the original SDM
lower-tail score criterion. The class rule is applied when that class is
predicted. The full-grid CIFAR and archived classifier analyses require at
least 20 retained true-class calibration examples. Calibration-frozen
temperature comparisons fit thresholds to match SDM admission counts within
predicted class on calibration. Retrospective comparisons match those counts
on test and use test labels to measure errors.

### 2.3 Metrics and uncertainty

We report full-coverage top-1 accuracy, NLL, multiclass Brier score, and expected
calibration error (ECE) using 15 bins. Smaller values of NLL, Brier and ECE are
better under their respective definitions; improvement in one need not imply
improvement in every other metric. Error AUROC/AUPRC treats prediction error as
the positive class. Risk-coverage calculations retain complete equal-confidence
groups, and AURC is the right-endpoint step integral including the first interval.
Lower AURC denotes less accumulated selective risk along that empirical ranking.
Retrospective curves do not fit the reported admission thresholds.

At each frozen admission rule, coverage is admitted count divided by evaluation
count; accepted accuracy is correct admitted count divided by admitted count.
Accepted accuracy is undefined with no admissions. We calculate 95% Wilson
intervals from saved per-image correctness and admission masks. These intervals
condition on the fitted rule and do not capture training-seed variability or
provide guarantees under shift. The original comparisons use one backbone seed
per dataset. The subset follow-up pairs each class draw with one training seed.

### 2.4 Matched corruption and far-OOD evaluation

The full matched evaluation uses 15 CIFAR-100-C corruptions at five severities
and the full SVHN test split as far-OOD for each CIFAR checkpoint. We verify
the checkpoints, representations and calibration identities and freeze
the original rules before evaluation. CIFAR-100-C derives from official test images, so its
slices reuse base image identities and are not independent replicated trials.
SVHN far-OOD is evaluated using false-admission rates and ID-versus-OOD AUROC,
not CIFAR classification accuracy. ResNet validation and ConvNeXt official test
are their respective ID references. The targeted ten-class CIFAR corruption
checks in Section 4 and the PathMNIST center-shift experiment in Section 3.8
use separate protocols.

### 2.5 Random class subsets and two-stage inference

Five draws with seeds 0–4 each choose ten distinct CIFAR-100 fine classes, with
overlap allowed between draws. Each draw trains a new ResNet-18 for 40 epochs
with the same fixed recipe and has 3,750 training images and nested calibration
sets of 250 and 1,000 images. The classifier and both confidence rules freeze
before official test scoring. Identity-adaptor SDM uses the frozen ResNet logits
and reference embeddings to construct its region at alpha .95. The temperature baseline chooses the largest whole-confidence-group
admission set reaching 95% empirical calibration precision with at least 100
admissions. Exact pixel matches to training or calibration images are screened
from the official test metrics.

The cascade answers with the ResNet prediction when its first-stage rule admits
an image and otherwise calls a separately trained 100-class ConvNeXt-Tiny. The
fallback ranks its logits within the known ten classes of that draw. Both cascades
and the ConvNeXt-only baseline use this same class restriction. The comparison
screens against the entire development population of both models and uses the
same 4,990 eligible draw-image observations for all routes. For a retrospective
equal-budget comparison, temperature confidence ranks the unlabeled test images
and admits the closest attainable count to SDM, keeping tied scores together.
A second comparison freezes the confidence cutoffs at the same admission budget
on calibration and reports the call counts they actually achieve on test.

For runtime, we use warmed live inference from decoded pixels to CPU predictions
on an Apple M5 Max with PyTorch MPS. Prefilled requests measure processing time.
A separate open-loop replay sends images one at a time at nominal rates of 40,
100 and 180 per second. One worker runs immediate ConvNeXt or dispatches batches
of up to eight at a 10 or 30 ms deadline. This timing also includes batch-fill
and worker-backlog wait. The streaming SDM path caches the exact reference
calculations and preserves the verified routing decisions.

## 3. Preliminary results

### 3.1 Temperature scaling improves ECE and NLL without changing accuracy

Table 1 separates ResNet validation from ConvNeXt official test. Accuracy and ECE
are percentages; NLL, Brier and AURC use their native scales. Calibration budgets
are examples per class. Raw softmax appears once per checkpoint even though the
collector repeats it in both paired ConvNeXt track groups.

**Table 1. CIFAR-100 clean probability and ranking metrics.**

| Population | Method | Calibration/class | Accuracy % | NLL | Brier | ECE % | AURC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet validation | Raw softmax | — | 73.84 | 1.0005 | 0.3699 | 8.61 | 0.07708 |
| ResNet validation | Temperature | 25 | 73.84 | 0.9394 | 0.3586 | 2.15 | 0.07762 |
| ConvNeXt test | Raw softmax | — | 88.45 | 0.5197 | 0.1790 | 5.96 | 0.03618 |
| ConvNeXt test | Temperature | 25 | 88.45 | 0.4945 | 0.1816 | 3.36 | 0.03394 |
| ConvNeXt test | Temperature | 100 | 88.45 | 0.4945 | 0.1815 | 3.45 | 0.03401 |
| ConvNeXt test | SDM identity | 25 | 88.45 | 2.2341 | 0.5416 | 47.00 | 0.04768 |
| ConvNeXt test | SDM identity | 100 | 88.45 | 1.7137 | 0.4251 | 34.34 | 0.02629 |

On ResNet validation, temperature scaling reduces ECE from 8.61% to 2.15% and
NLL from 1.0005 to 0.9394 while accuracy remains 73.84%. Its plain frozen rule
accepts 1,314 of 2,500 images (52.56% coverage); 1,243 of those predictions are
correct, giving 94.60% accepted accuracy with a 95% Wilson interval of
[93.24%, 95.69%]. The point estimate falls below the 95% target; an interval
containing 95% is not evidence that the target is maintained.

For ConvNeXt, temperature scaling reduces test ECE from 5.96% to 3.36% with
25 calibration examples per class, and to 3.45% with 100 per class. NLL decreases
from 0.5197 to approximately 0.4945 in both cases. Brier score increases slightly,
from 0.1790 to 0.1816/0.1815. Thus, the probability-metric changes are mixed rather
than a uniform improvement in every measure. Top-1 accuracy stays at 88.45%.

### 3.2 Better SDM ranking does not establish a usable reliability region

For CIFAR-100, enlarging SDM calibration support changes error AUROC from 0.8233
to 0.8915 and AURC from 0.04768 to 0.02629. The latter is below the raw-softmax
AURC of 0.03618. However, neither calibration budget yields a finite qualifying
region at alpha .95, and both frozen SDM policies admit zero test examples.
Accepted accuracy is therefore undefined. The retrospective ranking improvement
cannot be substituted for useful coverage at the prescribed admission rule.

The enlarged SDM track does not improve every confidence measure: its NLL is
1.7137 versus raw softmax’s 0.5197, and ECE is 34.34% versus 5.96%. Error AUPRC
is 0.4322 versus 0.5071 for raw softmax, despite the higher error AUROC. Thus,
there is no uniform ordering of the methods across calibration and ranking metrics.

The saved calibration summaries show distance signal zero fractions of 37.44%
and 14.61% in the standard and enlarged CIFAR tracks. These diagnostics help
identify questions about feature geometry and region construction; they do not
establish the cause of region failure. No post-test lowering of alpha or
threshold adjustment is used to turn the no-region outcome into a success.

### 3.3 Dataset checks show selective admissions on some clean tasks

**Table 2. Completed extra-dataset classifier accuracy and standard-track
softmax-to-temperature comparison.** Both methods share the listed test accuracy;
NLL uses its native scale and ECE is a percentage.

| Dataset | Test accuracy % | NLL raw → temperature | ECE % raw → temperature |
| --- | ---: | ---: | ---: |
| mnist | 99.65 | 0.1030 → 0.0190 | 8.72 → 0.18 |
| fashion_mnist | 95.02 | 0.2244 → 0.1853 | 6.85 → 1.74 |
| kmnist | 98.45 | 0.1386 → 0.0740 | 8.17 → 0.52 |
| emnist_balanced (October 29 addition) | 90.38 | 0.4009 → 0.3731 | 6.29 → 2.94 |

These four completed extra datasets show lower temperature-scaled ECE and NLL, but
similar-looking classification accuracies do not imply the same SDM admission
behavior. Table 3 uses each dataset's saved identity-adaptor policy at alpha .95.
Its intervals are calculated from the saved per-image decisions, rather than
filled from missing aggregate interval columns.

**Table 3. Frozen SDM admissions on completed ConvNeXt clean tests.** Accuracy
and coverage are percentages. Each bracket is a 95% Wilson interval conditional
on the fitted rule; 100% observed accuracy is not certainty of future correctness.

| Dataset | Calibration/class | Region found on calibration | Admitted / total | Coverage % | Accepted accuracy % [95% interval] |
| --- | ---: | --- | ---: | ---: | --- |
| cifar100 | 25 | No | 0 / 10,000 | 0.00 | Undefined |
| cifar100 | 100 | No | 0 / 10,000 | 0.00 | Undefined |
| mnist | 25 | Yes | 6,069 / 10,000 | 60.69 | 100.00 [99.94, 100.00] |
| mnist | 100 | Yes | 4,981 / 10,000 | 49.81 | 100.00 [99.92, 100.00] |
| fashion_mnist | 25 | No | 0 / 10,000 | 0.00 | Undefined |
| fashion_mnist | 100 | No | 0 / 10,000 | 0.00 | Undefined |
| kmnist | 25 | Yes | 3,314 / 10,000 | 33.14 | 100.00 [99.88, 100.00] |
| kmnist | 100 | Yes | 3,992 / 10,000 | 39.92 | 99.95 [99.82, 99.99] |
| emnist_balanced | 25 | No | 0 / 18,800 | 0.00 | Undefined |
| emnist_balanced | 100 | No | 0 / 18,800 | 0.00 | Undefined |

MNIST admits 60.69% of test images in the standard track and 49.81% in the
enlarged track, with no observed admitted errors in either. More calibration data
does not monotonically increase coverage. KMNIST admits 33.14% and 39.92%, with
zero and two admitted errors respectively. Fashion-MNIST has no qualifying region
in either track despite 95.02% full-coverage accuracy. These observations do not
support a universal claim that SDM forms a useful 95% region for vision tasks.
They also do not establish an advantage over global softmax/temperature admission
rules by themselves. Section 3.5 supplies the saved-output global-policy
comparison for all five completed ConvNeXt tasks; ResNet learned-SDM and
shifted-population comparisons remain unfinished.

### 3.4 EMNIST: improved ranking remains separate from useful admission

The October 29 addition verifies a completed 47-class EMNIST Balanced run on
18,800 official test images: 16,992 correct, or 90.38% full-coverage accuracy.
Its training, validation and enlarged-calibration indices are disjoint; the
standard calibration set is nested within the enlarged set. Each test class has
400 images. These checks establish artifact consistency, not a new independent
training replication.

**Table 4. EMNIST clean probability and ranking metrics.** ECE is a percentage;
NLL and AURC use their native scales. All methods retain the same class predictions.

| Method | Calibration/class | NLL | ECE % | Error AUROC | AURC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw softmax | — | 0.4009 | 6.29 | 0.8352 | 0.03964 |
| Temperature | 25 | 0.3731 | 2.94 | 0.8442 | 0.03686 |
| Temperature | 100 | 0.3726 | 2.76 | 0.8465 | 0.03615 |
| SDM identity | 25 | 1.7937 | 45.77 | 0.8310 | 0.03239 |
| SDM identity | 100 | 1.8077 | 51.30 | 0.8811 | 0.01912 |

SDM's enlarged track improves error AUROC and AURC relative to raw softmax,
while its exported NLL and ECE are worse. Neither SDM track finds a qualifying
alpha-.95 region, and both admit zero test images. Accepted accuracy is undefined.
Thus, a better retrospective ranking does not establish a useful frozen rule.
The SDM NLL/ECE values above are reconciled native exports; the verification
recomputes their ranking metrics and admission counts from saved per-image scores,
but does not reconstruct the full SDM probability matrices.

![EMNIST probability calibration and risk ranking](assets/emnist-clean-2026-10-29.png)

**Figure 1.** EMNIST's calibration and ranking measures disagree about method
ordering. Source: the October 29 snapshot, Table 4. ECE uses rate units in the
figure (0.063 corresponds to 6.3%). AURC is the step integral over whole-score
groups; neither panel measures coverage under the frozen SDM admission rule.

Saved calibration logits also permit a matched-checkpoint global-baseline
analysis without running the classifier. For each calibration budget we choose
the lowest attainable whole-group confidence threshold attaining empirical
95% calibration accuracy with at least 100 calibration admissions, using raw
softmax or the already fitted temperature. Only calibration inputs choose the
threshold. Applying each rule to saved test scores yields Table 5. This analysis
was constructed after historical test exploration and is not a blind prospective
validation. Its global empirical criterion differs from SDM's class-conditional
region construction.

**Table 5. EMNIST calibration-selected global admissions.** All percentages are
computed from saved per-image decisions; brackets are 95% Wilson intervals
conditional on each fitted rule.

| Method | Calibration/class | Test admitted / 18,800 | Test coverage % | Accepted accuracy % [95% interval] |
| --- | ---: | ---: | ---: | --- |
| Raw softmax | 25 | 15,934 | 84.76 | 96.13 [95.82, 96.42] |
| Temperature | 25 | 15,911 | 84.63 | 96.17 [95.86, 96.46] |
| Raw softmax | 100 | 16,866 | 89.71 | 94.56 [94.21, 94.90] |
| Temperature | 100 | 16,884 | 89.81 | 94.56 [94.21, 94.89] |

The 25/class rules have accepted-accuracy point estimates above 95%, whereas
both 100/class rules fall below it while admitting more images. More calibration
support does not guarantee higher held-out accepted accuracy under this empirical
selection rule. These results do not show a causal effect of calibration-set size
or establish a shift guarantee; they are a single-checkpoint, single-seed comparison.

### 3.5 Frozen global rules on all completed ConvNeXt tasks

A separate [saved-output analysis packet](assets/clean-analysis-2026-10-29/evidence.json)
extends the EMNIST comparison to all five completed ConvNeXt classifiers. Every
row uses its own checkpoint and official test population. Calibration selects the
largest whole-score-group coverage at empirical accuracy >=95%, with at least
100 calibration admissions. Temperatures are the saved fits, not retuned on test.
This is a retrospective analysis after historical test exploration; it does not
supply evidence about corruption, OOD or unrun training seeds.

**Table 6. Calibration-selected temperature rules across completed tasks.**
Coverage and accepted accuracy are percentages. Exact counts, Wilson intervals,
raw-softmax/SDM policies and confidently-wrong rates accompany all 30 policy rows
in the packet. Calibration support is per class.

| Dataset | Coverage, 25/class % | Accepted accuracy, 25/class % | Coverage, 100/class % | Accepted accuracy, 100/class % |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-100 | 85.09 | 95.06 | 84.88 | 95.11 |
| MNIST | 99.81 | 99.70 | 99.97 | 99.66 |
| Fashion-MNIST | 99.60 | 95.24 | 98.05 | 96.03 |
| KMNIST | 99.48 | 98.73 | 99.85 | 98.57 |
| EMNIST Balanced | 84.63 | 96.17 | 89.81 | 94.56 |

These conditional accuracies must be read with coverage. The MNIST and KMNIST
classifiers already exceed the target at full coverage, whereas CIFAR-100 requires
substantial abstention. EMNIST's enlarged-calibration rules miss the held-out
accuracy target despite reaching it on calibration. The dataset rows are separate
experiments; their numerical differences do not isolate architecture or task
complexity effects. SDM uses a different class-conditional policy and has the
admissions in Table 3; a global threshold's usable coverage is not proof of a
statistical guarantee equivalent to SDM's intended criterion.

### 3.6 Directed confusions and reproducible error examples

The packet checks every test ID, target, predicted label and correctness flag
against the saved output arrays. Confusion matrices sum to the full test
population and their traces equal the recorded correct counts. Directed pairs
are selected by largest error count, breaking ties by class IDs. Each gallery
selects the three largest saved standard-track temperature confidences among
errors, breaking ties by test ID. These choices are descriptive after test
exploration; selected cases do not estimate an overall error frequency.

**Table 7. Most frequent directed confusion in each completed task.** Counts
have different class supports and cannot be compared as normalized error rates
across datasets. The packet includes all class supports and recalls.

| Dataset | True class | Predicted class | Error count |
| --- | --- | --- | ---: |
| CIFAR-100 | maple_tree | oak_tree | 16 |
| MNIST | 4 - four | 9 - nine | 4 |
| Fashion-MNIST | T-shirt/top | Shirt | 62 |
| KMNIST | na | o | 23 |
| EMNIST Balanced | F | f | 137 |

The confusions suggest classes to inspect, not a causal explanation for SDM
region failure or proof of incorrect labels. In particular, upper/lower-case
handwriting and tree categories can look similar at the displayed resolution,
but this analysis does not adjudicate annotation validity.

Full confusion matrices are provided as integer counts and row-normalized
heatmaps. Row labels are true classes and column labels are predictions; class
supports remain available so counts can be normalized appropriately.

| Dataset | Counts | Heatmap |
| --- | --- | --- |
| CIFAR-100 | [CSV](assets/clean-analysis-2026-10-29/cifar100-confusion.csv) | [PNG](assets/clean-analysis-2026-10-29/cifar100-confusion-matrix.png) |
| MNIST | [CSV](assets/clean-analysis-2026-10-29/mnist-confusion.csv) | [PNG](assets/clean-analysis-2026-10-29/mnist-confusion-matrix.png) |
| Fashion-MNIST | [CSV](assets/clean-analysis-2026-10-29/fashion_mnist-confusion.csv) | [PNG](assets/clean-analysis-2026-10-29/fashion_mnist-confusion-matrix.png) |
| KMNIST | [CSV](assets/clean-analysis-2026-10-29/kmnist-confusion.csv) | [PNG](assets/clean-analysis-2026-10-29/kmnist-confusion-matrix.png) |
| EMNIST Balanced | [CSV](assets/clean-analysis-2026-10-29/emnist_balanced-confusion.csv) | [PNG](assets/clean-analysis-2026-10-29/emnist_balanced-confusion-matrix.png) |

![CIFAR-100 high-confidence error examples](assets/clean-analysis-2026-10-29/cifar100-errors.png)

**Figure 2.** Three selected CIFAR-100 errors. Labels, confidence values and test
IDs come from the same saved checkpoint/population as Table 6. The public dataset
images are illustrative excerpts, not a new independent evaluation.

![EMNIST high-confidence error examples](assets/clean-analysis-2026-10-29/emnist_balanced-errors.png)

**Figure 3.** Three selected EMNIST errors, displayed upright using the experiment's
transpose. Selection follows the confidence/ID rule above.

The complete figure packet provides [CIFAR-100 confusions](assets/clean-analysis-2026-10-29/cifar100-confusions.png),
[MNIST confusions](assets/clean-analysis-2026-10-29/mnist-confusions.png) and
[examples](assets/clean-analysis-2026-10-29/mnist-errors.png),
[Fashion-MNIST confusions](assets/clean-analysis-2026-10-29/fashion_mnist-confusions.png)
and [examples](assets/clean-analysis-2026-10-29/fashion_mnist-errors.png),
[KMNIST confusions](assets/clean-analysis-2026-10-29/kmnist-confusions.png) and
[examples](assets/clean-analysis-2026-10-29/kmnist-errors.png), and
[EMNIST confusions](assets/clean-analysis-2026-10-29/emnist_balanced-confusions.png).

### 3.7 Random class subsets, fallback routing and serving latency

SDM admitted images in four of the five random class draws at both calibration
budgets. With 100 calibration images per class, its held-out precision ranged from
98.5% to 100% across those four draws, at 23.4–52.8% coverage. It abstained on all
1,000 eligible images in the fifth draw. Temperature softmax admitted 60.5–82.0%
of eligible images at 93.7–96.6% precision across the five draws.

**Table 8. Selective prediction on the ten-class CIFAR-100 draws with 100
calibration images per class.** Precision is conditional on admission. Coverage
uses all eligible images in the draw.

| Draw | Eligible | SDM correct / admitted | SDM coverage | Temperature correct / admitted | Temperature coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,000 | 520 / 528 | 52.8% | 768 / 820 | 82.0% |
| 2 | 1,000 | 487 / 494 | 49.4% | 679 / 703 | 70.3% |
| 3 | 1,000 | 273 / 276 | 27.6% | 719 / 762 | 76.2% |
| 4 | 996 | 233 / 233 | 23.4% | 632 / 671 | 67.4% |
| 5 | 1,000 | 0 admitted | 0.0% | 573 / 605 | 60.5% |


In the retrospective cascade comparison, temperature confidence matched SDM's
fallback-call count exactly in all ten draw-by-budget comparisons. It produced
more correct predictions in five comparisons and tied in five. At the
calibration-frozen operating points, temperature produced more correct predictions
in five comparisons, tied in four, and got one fewer right in one comparison.
Held-out fallback rates differed by up to 3.7 percentage points. The absolute
changes in correct predictions were small, so the result supports a narrow
comparison of the tested routes.

![Coverage and selective precision by routing method, with matched-budget differences in correct predictions](assets/cifar-cascade-2026-11-29.png)

**Figure 4. Selectivity and cascade accuracy on the same five class draws.**
The left panel shows held-out precision and coverage at the 100-per-class
calibration budget. The fifth SDM draw has zero admissions and undefined precision,
so it has no point in that panel. The right panel shows the difference in correct
final predictions when both cascades made the same number of ConvNeXt calls.
It includes both calibration budgets.

With requests ready to process, temperature routing and both SDM scoring paths first surpassed
ConvNeXt-only throughput at batch size eight among the sizes tested. At batch
size 32, cached SDM processed 243.6 images/s and ConvNeXt alone processed
181.7 images/s. ConvNeXt alone had the lowest single-image median and p95.
When images arrived individually at 100 or 180 per second, every batching
configuration lowered arrival-to-prediction p95 relative to immediate ConvNeXt
in the original high-contention runs. Routing's additional benefit varied
with the run.

**Table 9. Arrival-to-prediction p95 at 180 images/s with a 10 ms batching
deadline.** The three batched paths use the same batch cap and arrival trace
within each run. Immediate ConvNeXt handles one image at a time.

| Run | Immediate ConvNeXt | Batched ConvNeXt | Temperature routing | Cached SDM |
| --- | ---: | ---: | ---: | ---: |
| Main sweep | 6,213.1 ms | 713.8 ms | 2,902.7 ms | 899.9 ms |
| Short repeat | 871.9 ms | 144.5 ms | 556.8 ms | 107.7 ms |
| High-load repeat | 2,277.4 ms | 1,004.3 ms | 145.4 ms | 1,405.8 ms |


At 40 arrivals/s, immediate ConvNeXt had the lowest p95 in the short repeat.
Several batches stalled for seconds in the main run on the shared host. The
ranking among batched alternatives changed across repeats, which limits any
claim about the fastest routing method under a target serving load.

An AC-powered repeat at lower observed host load used the same images and
arrival schedules as the main sweep. Immediate ConvNeXt had the lowest p95
at 40 arrivals/s (28.8 ms). At 100 arrivals/s, p95 for immediate inference and the
10 ms batching configurations fell within 1.4 ms of each other. At 180 arrivals/s
with a 10 ms batching deadline, p95 reached 73.0 ms for batched ConvNeXt, 59.3 ms
for temperature routing and 57.4 ms for cached SDM. [Streaming repeat](https://github.com/Catpockets/sdm-vision-reliability/pull/39)

At 180 arrivals/s and a 10 ms deadline, cached SDM was faster than batched
ConvNeXt in three of five draws in the lower-load repeat and in one of five
draws in the original run. At that setting, cached SDM used ConvNeXt on 655
of 960 requests in each run. The [paired queue evidence](assets/cifar-paired-queue-evidence.json)
includes p50 and p95 for end-to-end latency, batch-fill wait, worker backlog
and service time, plus exact fallback counts. These percentiles summarize
each component separately.

The paired replay also illustrates the difference between optimizing p95 and
serving correct predictions by a fixed response deadline. In the repeated
Poisson sweep at 180 arrivals/s, cached SDM had a pooled p95 of 236.6 ms and
batched ConvNeXt had a p95 of 284.7 ms. At a 100 ms response deadline cached
SDM returned 334 correct predictions, while batched ConvNeXt returned 380
out of 640 requests. [Response deadline audit](https://github.com/Catpockets/sdm-vision-reliability/pull/54)

A live follow-up withheld ConvNeXt fallback when less than 30 ms remained
after scoring a request with a 100 ms response budget. On Poisson arrivals at
180/s, the guard increased cached SDM's correct on-time predictions from 342
to 502 out of 640 in the first sweep and from 101 to 333 in the repeat.
Overall accuracy went from 97.0% to 93.4% and 91.2%, respectively. The
temperature cascade also delivered more correct predictions on time in
both high-rate sweeps, while at 100 Poisson arrivals/s its correct on-time
count dropped from 465 to 402. These are observations from one shared host
and one fixed fallback reserve. [Live fallback budget experiment](https://github.com/Catpockets/sdm-vision-reliability/pull/55)

A separate reserve sweep compared 10, 30 and 50 ms reserves with a
ResNet-only control at 180 arrivals/s. Across two sweeps with Poisson and
periodic arrivals, ResNet alone delivered the most correct predictions within
100 ms in three of four comparisons. In the repeated Poisson condition,
temperature routing with a 50 ms reserve delivered 178 correct predictions
on time and 416 overall, compared with 125 and 402 for ResNet alone, out of
480 requests. Overall accuracy across guarded configurations peaked at
422/480 (87.9%). Both sweeps ran with substantial background load on one
host. [Reserve sweep](https://github.com/Catpockets/sdm-vision-reliability/pull/57) ·
[Counts and observed tradeoffs](assets/cifar-reserve-sweep-evidence.json)

A further experiment skipped cached SDM score computation when no request in a
batch could still use ConvNeXt under the fallback budget. In matched batches
with fallback disabled, the shortcut returned the same saved ResNet
predictions and saved a median 0.67, 0.85 and 1.00 ms per batch at sizes 1, 4
and 8 for draws with a shared SDM region. The live 180-arrivals/s replay
showed mixed deadline outcomes, including a repeat in which the shortcut never
activated. At 360 arrivals/s, the shortcut activated for 31 Poisson requests
and 11 periodic requests. These runs establish the cost of the skipped
computation. End-to-end deadline outcomes varied with the queue.
[Expired-batch experiment](https://github.com/Catpockets/sdm-vision-reliability/pull/59) ·
[Live and matched-batch evidence](assets/cifar-expired-score-evidence.json)

A mixed-batch follow-up restricted scoring to requests with remaining
fallback budget. On matched eight-image batches, gathering arbitrary
eligible rows saved a median 0.12 ms with one eligible request and added
1.21 ms with four eligible requests. Treating a contiguous eligible suffix
as a view saved 0.89 ms with one eligible request and added 1.16 ms with
seven. Routing and prediction checks matched the saved outcomes across all
three live sweeps. Correct on-time counts varied across arrival patterns and
replays. The batch shortcut and partial scoring remain separate benchmark
options. [Partial scoring experiment](https://github.com/Catpockets/sdm-vision-reliability/pull/61) ·
[Mixed-batch and live evidence](assets/cifar-eligible-score-evidence.json)

### 3.8 PathMNIST center shift, compact models, and live routing

PathMNIST's official test split comes from a second center. We held out 6,505
patches from that split and reserved 675 for target-center calibration. Source
calibration came from the official validation split. For each of three training
seeds and two training budgets, both calibration origins used three draws with
equal budgets of 25 or 50 labels per class. All policies for a given backbone
used the same source reference bank and evaluation cohort. Exact pixel
screening found zero matches to the development sets.
[Equal-budget protocol](pathmnist-center-calibration.md) ·
[Training sensitivity](pathmnist-backbone-sensitivity.md)

The shared SDM rule admitted no patches in 72 calibration fits.
Class-specific SDM admitted patches in 70 fits and achieved at least 95%
observed precision in each nonempty fit. Switching to target-center
calibration widened coverage in 21 of 36 matched fits and narrowed it in
15. The patch-level fits share one target center and reuse both calibration
and evaluation examples.

We then trained a compact and a standard ResNet-18 on the same 6,750 source
patches for 16 epochs per seed. Compact-only beat standard-only for all
three same-seed model pairs. The same-seed SDM cascades skipped 430–1,414
standard-model calls, and compact-only returned 10–236 more correct
predictions in all 36 fits. Across all nine compact/standard pairings, the
SDM cascade beat compact-only in 24 of 108 fits. At exactly matched held-out
admission counts within each predicted class, the SDM cascade beat
retrospective temperature routing 13 times, tied 94 times, and lost once.
The retrospective control uses held-out score ranks to match the call
budget. [Accuracy and call-count replay](pathmnist-compact-cascade.md)

![PathMNIST standalone accuracy by seed, single-request p95 by device, and batched MPS p95 by arrival rate](assets/pathmnist-paper-evidence.png)

**Figure 6.** Panel A compares the standalone backbones on all 6,505 held-out
patches. Panel B shows warmed p95 for each path on CPU and MPS using one
request in flight. Panel C shows the two MPS repeats with an eight-request
batch cap and an 8 ms deadline. Circles and diamonds identify the two
repeats. The latency panels use the seed-42 model pair and the same frozen
target-center calibration policy.

On a single request, SDM and frozen temperature routed around 11.9% and 14.6%
of standard-model calls, respectively. Both had higher p95 than standard-only
on CPU and MPS. With arrivals paced at 60, 240, and 750 patches/s, we also
measured queueing and batch-fill wait. At 60 arrivals/s, batch size stayed at
one and the deadline added about 10 ms of p95 fill time. At 750 arrivals/s,
batching reduced backlog for both cascades. The batched compact-only path
had the lowest p95 in both repeats, at 11.74–12.07 ms. Neither cascade beat
both standalone paths in either repeat at any tested rate and batch setting.
The queue results use the controlled MPS rerun following sleep and wake
interruptions in the initial sweeps.
[Single-request benchmark](pathmnist-single-request-latency.md) ·
[Live arrival benchmark](pathmnist-batch-fill-latency.md) ·
[Reconciled data](assets/pathmnist-paper-evidence.json)

A separate shared-host sweep paired periodic arrivals with eight-request
bursts at the same mean rate. At 750 requests/s and an eight-request batch cap,
temperature routing beat standard-only p95 in three of three burst repeats
and zero of three periodic repeats. Compact-only remained faster in all
three burst repeats. Wide repeat-to-repeat timing variation limits attribution
to the arrival profile. [Bursty arrival benchmark](pathmnist-batch-fill-latency.md#bursty-arrivals)

### 3.9 Full-label CIFAR corruption and SVHN far-OOD

Both seed-42 backbones were evaluated on every CIFAR-100-C slice with
10,000 test images per slice. The original frozen SDM gates admitted nothing for
either backbone. Fine-label ResNet temperature scaling reached 95%
observed precision in two of 75 slices. ConvNeXt temperature scaling
reached that target in one slice with 25 calibration labels per class
and three with 100. At severity-five Gaussian noise, precision fell to
5.89% for fine-label ResNet and 16.89% for the enlarged ConvNeXt policy.
The enlarged ConvNeXt SDM score had lower grouped AURC in 27 slices,
while temperature had lower AURC in 48. At 25 labels per class,
temperature had lower AURC in all 75. [Full paired corruption report](https://github.com/Catpockets/sdm-vision-reliability/blob/858a88a7993b9faea29143999ddaa7ed8bfe8c12/docs/cifar-convnext-complete-grid.md)

Coverage-at-95% diagnostics show a divergence between the ranking and the
frozen rule. The enlarged ConvNeXt SDM ranking reached 95% observed test
precision with at least 100 admissions in 71 of 75 corruption slices. The
corresponding temperature score did so in 36 slices. At severity-five
Gaussian noise the SDM ranking's largest qualifying subset contained 184
images, while its frozen rule still admitted zero. These diagnostic cutoffs
use held-out labels. [Risk–coverage and calibration evidence](https://github.com/Catpockets/sdm-vision-reliability/blob/27e105e9e1a4707e00a5afbeafe88d5ab0f22243/docs/cifar100-risk-coverage.md)

On all 26,032 SVHN test images, enlarged ConvNeXt SDM ranked in-distribution
CIFAR above SVHN with AUROC .897, compared with .809 for temperature. At
25% diagnostic CIFAR coverage it admitted 2 SVHN images, while temperature
admitted 1,851. Fine-label ResNet went in the other direction, with 242
SVHN images admitted by the learned SDM score and 45 by temperature at
the same diagnostic coverage. The diagnostic cutoffs use clean evaluation
scores. The original frozen SDM policies admitted zero CIFAR and SVHN images, so
the useful score separation came from the ranking comparison.
[Full SVHN report](https://github.com/Catpockets/sdm-vision-reliability/blob/8c7ea02bd3c5e1ee6f8721883afe80a76eeed194/docs/cifar-far-ood-results.md)

#### Class-specific admission and glass blur

With 100 calibration labels per class, class-specific ConvNeXt SDM admitted
predictions in all 75 slices. It reached at least 95% observed precision in
70 slices and also admitted at least 100 predictions in 63. Temperature with
matched per-class calibration counts reached both targets in 53 slices.
At severity-five Gaussian noise, class-specific SDM admitted 14 predictions
and classified all 14 correctly. [Full class-specific report](cifar100-class-specific-shift.md)

On the SVHN far-OOD split, these 100-label class-specific rules admitted
3,889 clean CIFAR predictions and falsely admitted 32 of 26,032 SVHN
images. Temperature matched by class on calibration admitted 3,858 clean
predictions and 733 SVHN images. A separate diagnostic at identical
clean test admission counts per class yielded 26 expected SVHN false
admissions for the SDM scores and 627 for temperature.
[Class-specific SVHN report](cifar100-class-specific-svhn.md)

On all 10,000 Fashion-MNIST test images, a second out-of-distribution
population, those same 100-label rules falsely admitted seven images for
class-specific SDM and 280 for calibration-matched temperature. At the
same per-class clean test count, the SDM and temperature scores yielded
six and 261 expected false admissions. Both evaluations used the same
CIFAR-100 ConvNeXt checkpoint. [Fashion-MNIST far-OOD report](cifar100-class-specific-fashion-ood.md)

On the closer CIFAR-10 comparison, two test images matched CIFAR-100 pixels
exactly and were excluded. The same class-specific rules admitted 277 of
the remaining 9,998 images, compared with 1,134 for calibration-matched
temperature. This comparison measures admission outside the CIFAR-100
label task on a dataset with related categories.
[CIFAR-10 overlap-screened report](cifar100-class-specific-cifar10.md)

The frozen 100-label policies can be compared on hypothetical mixtures of
clean CIFAR-100 and one of the three OOD populations. The table gives the
largest share of **incoming** OOD requests compatible with 95% precision
among admitted predictions at the observed component rates.

| Frozen policy | Clean correct / admitted | CIFAR-10 | SVHN | Fashion-MNIST |
| --- | ---: | ---: | ---: | ---: |
| Shared SDM | 0 / 0 | — | — | — |
| Class-specific SDM | 3,878 / 3,889 | 41.07% | 94.02% | 96.50% |
| Class-matched temperature | 3,807 / 3,858 | 11.64% | 34.66% | 34.79% |
| Global temperature | 8,073 / 8,488 | 0.23% | 0.27% | 0.44% |

For an OOD share `p`, let `C` and `A` be the clean correct-admission and
total-admission rates, each per clean request, and `B` be the OOD admission
rate per OOD request. Mixture precision is `(1−p)C / ((1−p)A + pB)`.
Each OOD admission counts as an error. Shared SDM admits nothing across these
populations, leaving its precision undefined. The ceilings use one checkpoint
and fixed empirical rates, with no minimum coverage requirement. They describe
the tested populations and carry no deployment guarantee. Reproduce the table
with `python scripts/audit_cifar_ood_prevalence.py`.

All five class-specific precision misses occurred under glass blur. Of 71
admitted errors, 66 came from images the backbone classified correctly when
clean and 67 were predicted as leopard. The 90%-retention logit-margin guard
removed 9.7% of clean admissions and changed pooled glass-blur precision
from 88.69% to 88.77%. A second backbone agreed on 70 of the 71 wrong labels.
Requiring exact agreement removed one error and 36 correct predictions.
Both label-agreement policies met the joint precision and coverage target
on the same 63 slices as the original class-specific rule.
[Paired errors](cifar100-glass-blur-errors.md) ·
[Margin guard](cifar100-margin-guard.md) ·
[Backbone agreement](cifar100-backbone-agreement.md)

### 3.10 One-epoch CIFAR-10 and in-distribution SVHN

In a separate one-epoch ConvNeXt-Tiny run for each dataset, CIFAR-10 reached
95.75% top-1 on 10,000 official test images and SVHN reached 94.46% on
26,032 official test images. With 100 calibration labels per class, frozen
SDM admitted 4,055 CIFAR-10 predictions with two errors (40.55% coverage)
and 3,442 SVHN predictions with nine errors (13.22% coverage). At its own
frozen operating point, temperature softmax admitted 99.90% of CIFAR-10
and 96.14% of SVHN at 95.82% and 96.22% precision, respectively. Temperature
softmax had lower NLL and ECE at both budgets. The audit rebuilt the SDM
rules from calibration embeddings and matched all test admissions.
[One-epoch report](https://github.com/Catpockets/sdm-vision-reliability/blob/122d6e2e49f9802a9cf91dce1b5dc5ff9ddb0304/docs/cifar10-svhn-one-epoch.md)

Matching the test admission count inside each predicted class reduced the
precision gap. At 100 calibration labels per class, SDM and temperature
softmax made two and four errors among 4,055 CIFAR-10 admissions, and nine
and 16 errors among 3,442 SVHN admissions. The smaller calibration budget
showed the same absolute SDM advantage on both datasets. Separately, frozen
temperature thresholds that matched every class count on calibration admitted
148–940 more predictions on test. Results use one training seed.
[Coverage-matched analysis](https://github.com/Catpockets/sdm-vision-reliability/blob/d3309e48382ece7655c55b6d17187c253261466e/docs/cifar10-svhn-matched-coverage.md)

Applying the same test-count comparison to the archived 20-epoch runs yielded
four nonempty comparisons. MNIST and KMNIST tied temperature softmax on errors
at both calibration budgets. Fashion-MNIST and EMNIST Balanced had zero frozen
SDM admissions at both budgets. The CIFAR-10 and SVHN result therefore varies
across tasks. These runs used one training seed per dataset and different
training budgets across datasets.
[Archived comparisons](https://github.com/Catpockets/sdm-vision-reliability/blob/3b95a748b8a8f1e3d96ffe609c1523ae5a726db4/docs/archived-matched-coverage.md)

### 3.11 Calibration-subset sensitivity on CIFAR-10 and SVHN

Across 30 nested redraws from each fixed calibration pool, the numbers of
nonempty SDM rules at 25, 50, and 75 labels per class were 16, 23, and 24
for CIFAR-10 and 15, 25, and 30 for SVHN. Six CIFAR-10 rules disappeared
between 50 and 75 labels, even though seven others formed. At matched test
counts within each predicted class, SDM made fewer errors than temperature
softmax in all 133 nonempty comparisons. Among draws with zero SDM
admissions, the separately calibrated global temperature cutoff reached
95% held-out precision in 27 of 27 CIFAR-10 draws and 14 of 20 SVHN draws.
Draws share their calibration pool, checkpoint, and official test set.
[Calibration-subset study](https://github.com/Catpockets/sdm-vision-reliability/blob/a3d472c02768ab8a2a2a5c4dfa03b80f1ac49e9e/docs/calibration-draw-sensitivity.md)

In 40 of the 47 failed shared-rule fits, every class passed at some cutoff,
while none passed jointly at a single cutoff. Separate class rules with at
least 20 retained calibration examples recovered admissions in 41 draws, at
4.26–50.21% test coverage and at least 99.55% test precision. At matched
counts by predicted class, class-specific SDM made fewer errors than temperature
in 32 draws, tied in seven, and made more errors in two. This uses the same
fixed calibration pools, checkpoints, and test splits.
[Class-specific recovery study](https://github.com/Catpockets/sdm-vision-reliability/blob/29427f4b210f77dce2c075b06b838dc4c091b5d0/docs/calibration-rule-recovery.md)

### 3.12 Class-specific recovery on archived 20-epoch runs

The original shared gates admitted nothing on Fashion-MNIST and EMNIST
Balanced. At 100 calibration labels per class, class-specific rules admitted
1,496 of 10,000 Fashion-MNIST predictions with zero errors and 2,060 of 18,800
EMNIST predictions with one error. At those exact test counts per predicted
class, temperature made zero and nine errors, respectively. The archived
replay also includes MNIST and KMNIST as comparisons.
[Archived class-specific results](archived-class-specific-selection.md)

The redraw study used 30 nested calibration draws per dataset at 25, 50,
and 75 labels per class. The shared rules admitted zero predictions.
Class-specific rules admitted predictions in 90 of 90 Fashion-MNIST draws
and 87 of 90 EMNIST draws, reaching at least 95% observed precision in all
177 nonempty draws. At matched test counts, class-specific SDM made fewer
errors than temperature's expected count in 58 draws and tied in 119.
Increasing from 50 to 75 labels reduced admissions in 10 Fashion-MNIST
draws and 11 EMNIST draws. The draws reused one checkpoint, calibration pool
and official test set per dataset. [Redraw protocol and counts](archived-calibration-redraws.md)

![Coverage across nested calibration draws for Fashion-MNIST and EMNIST Balanced](assets/archived-calibration-coverage.png)

**Figure 7.** Each thin line connects the test coverage for one nested draw
across the three calibration budgets. Diamonds show the median coverage at
each budget, including draws with zero admissions.

## 4. Failure analysis and limitations

Three distinct behaviors must remain separate: the model's label accuracy,
probability calibration, and the usefulness of its admission rule. CIFAR-100's
enlarged SDM track improves AURC while failing to form a qualifying region; MNIST's
larger calibration track reduces coverage despite perfect observed admitted
accuracy. These are findings to explain, not reasons to select a favorable metric
and suppress the rest.

The fifth random class draw illustrates the constraint imposed by a single
shared similarity cutoff. Every class reached alpha .95 at some calibration
cutoff. At most nine classes passed together. With 25 calibration images per
class, one of eight retained mouse images at the strongest all-class cutoff
fell below the score target even though all eight were classified correctly.
With 100 images per class, two of 32 retained bridge images fell below the target
and were classified as mountain and train. Tightening the cutoff eventually
removed all turtle examples. This audit used calibration data and the original
fixed SDM rule. [Classwise cutoff audit](https://github.com/Catpockets/sdm-vision-reliability/pull/41)

An exploratory follow-up gave each class its own cutoff under the same SDM
calibration score rule. With a minimum of one retained true-class calibration
image, coverage increased in all ten draw-by-budget comparisons and observed
aggregate precision stayed above 95%. On draw five the rule recovered 355 correct
predictions among 364 admissions with 25 calibration images per class, and
441 among 452 with 100. At the larger budget the predicted-dolphin group was
59/64 correct. Across draws and budgets, 12 of the 94 predicted-class groups
with at least 20 admissions fell below 95% observed precision. The class-specific
rule was assessed on previously inspected test images. [Class-specific cutoff experiment](https://github.com/Catpockets/sdm-vision-reliability/pull/42)

A class-specific temperature comparator also matched all 200 predicted-class
admission budgets on calibration. On test, its frozen cutoffs produced coverage
differences of up to 4.6 percentage points. In the separate retrospective
ranking comparison with exactly equal held-out counts within predicted class,
temperature precision was higher in ten of the 18 comparisons with admissions,
SDM was higher in three, and five tied. This exploratory comparison used the
eligible test confidence rankings to match the admission counts. [Class-specific score comparison](https://github.com/Catpockets/sdm-vision-reliability/pull/42)

The same clean-calibration cutoffs were applied to paired CIFAR-100-C Gaussian
noise and motion blur at severities 1, 3 and 5. With 100 calibration images per
class and the minimum-one-support gates, class-specific SDM had 97.3% pooled
precision at 50.1% coverage on clean images. At severity five, precision was 89.2%
for both corruptions, at 30.3% coverage for noise and 31.5% for blur. The matched
temperature gates had 91.6% and 90.5% precision, respectively. Class-specific
SDM reached 95% observed precision in all five clean draws and in one of five
draws for each severity-five corruption. These summaries describe the sampled
draws, which overlap in their classes and reuse image IDs across conditions.
[Frozen cutoff corruption replay](https://github.com/Catpockets/sdm-vision-reliability/pull/43)

The full cascade replay used the same frozen admissions and a ConvNeXt fallback
restricted to each draw's ten classes. On clean inputs, the class-specific SDM
cascade achieved 96.37% accuracy and used ConvNeXt on 49.9% of inputs. ConvNeXt
alone achieved 97.43%. At severity-five Gaussian noise, the cascade reached
49.94% accuracy with a 69.7% fallback share, while ConvNeXt alone reached 37.56%
and ResNet alone reached 65.65%. At severity-five motion blur, the cascade
reached 84.65% accuracy with a 68.5% fallback share, while ConvNeXt alone reached
85.71%. Which backbone was more accurate depended on the corruption.
[Paired full-cascade corruption replay](https://github.com/Catpockets/sdm-vision-reliability/pull/44)

An exploratory override used the 99th percentile of a local pixel-variation
score on clean validation images. When a test image exceeded that cutoff, the
replay used ResNet's prediction. The class-specific SDM cascade improved from
49.94% to 65.65% accuracy on severity-five Gaussian noise, routing every input
to ResNet. Accuracy fell from 83.85% to 83.23% on severity-one noise and from
96.37% to 96.27% on clean images. No tested motion-blur images exceeded the
cutoff. The rule was designed after inspecting these corruption families, so
the replay describes performance on the selected conditions.
[Noise override experiment](https://github.com/Catpockets/sdm-vision-reliability/pull/45)

A second replay held the override cutoff fixed and tested shot noise, impulse
noise and JPEG compression. At severity five, the override raised SDM cascade
accuracy from 51.48% to 68.12% under shot noise and reduced it from 57.05% to
49.36% under impulse noise, where every input switched to ResNet. SDM cascade
accuracy changed by at most 0.08 percentage points on the two JPEG slices.
These results show that the pixel score can detect strong variation in both
noise families while the accuracy effect of switching backbones depends on
the corruption. [Frozen override transfer experiment](https://github.com/Catpockets/sdm-vision-reliability/pull/46)

An allocation audit compared frozen routing to uniform random selection at the
same number of ConvNeXt calls within each draw. Class-specific SDM exceeded
random allocation in 64 of 65 draw and condition comparisons. On severe shot
noise, it reached 51.48% accuracy versus 48.02% expected under random selection.
On the inputs sent to ConvNeXt, fallback corrected 388 ResNet predictions and
introduced 1,218 errors. Assigning the same calls with knowledge of both
model predictions' correctness would reach 69.24%. That retrospective ceiling
quantifies the headroom available at the measured call budget.
[Fallback allocation audit](https://github.com/Catpockets/sdm-vision-reliability/pull/47)


![A comparison of fallback allocation and the noise override on clean inputs and five severe corruptions](assets/cifar-corruption-evidence.png)

**Figure 5.** The left panel compares class-specific SDM to random assignment and
a label-aware upper bound at the same ConvNeXt call count in each draw. The right
panel shows the change after applying the noise override to SDM and matched
temperature routing. Both use 100 calibration images per class and the
minimum-one-support policies. The panels show clean inputs and severity-five
corruptions. The [companion data](assets/cifar-corruption-evidence.json) include
all 13 conditions and the five draw-level rows for each policy.

Possible explanations include class-conditional support, tied confidence groups,
distance/similarity distributions and differences in region construction. No
controlled ablation in this snapshot identifies one of these as the mechanism.
The learned ResNet adaptor and ConvNeXt identity adaptor also differ in predictions
and fitting, so their behavior cannot isolate an architecture effect.

The original experiments use one backbone seed per dataset, and the five completed ConvNeXt tasks are
only a subset of the planned seven. The protocols use different architectures,
pretraining, training supports, transforms and checkpoint-selection rules.
ResNet validation is not the ConvNeXt final-test population. Historical project
test exploration and preparation of the analysis plan after viewing some results
also prevent presenting this work as a fully blind preregistered evaluation.
The five random subset tasks are exploratory clean-data experiments. Draws can
share test images, and their seeds vary class membership and model training
together. The ten-class shortlist and local workload define the scope of the
cascade results. Streaming measurements use finite, scheduled arrivals from
decoded pixels on one shared machine. They cover preprocessing and compute,
queue wait and fallback. Networking and external request preparation sit
outside the measurement.

The October 29 source audit reproduced tied-confidence threshold defects in
legacy ResNet notebooks 04–10 and validation-dependent coverage matching in
07, 09 and 10. Their saved tables and narrative comparisons are not incorporated
as verified numerical evidence here. [PR #33](https://github.com/Catpockets/sdm-vision-reliability/pull/33)
repairs those paths and the class-sweep evaluator; source repairs alone do not
revalidate old numbers. The October 20 campaign snapshot uses the separately
recorded grouped-metric definition and is preserved unchanged. New Imagenette,
selected-class and class-sweep findings require matching checkpoint/split/SDM
artifacts and corrected offline evaluation before inclusion. Observing overlapping
intervals does not establish equivalence, and empirical classwise calibration
criteria do not become guarantees on arbitrary new distributions.

## 5. Questions for the SDM methodology discussion

Ask the method author to distinguish estimator assumptions from implementation
choices before adding new experiments:

1. In the identity-adaptor implementation, which calibration diagnostics best
   explain no finite alpha-.95 region despite improved error ranking? Supply the
   observed CIFAR distance-zero fractions and class-support summaries.
2. Are the learned-adaptor and identity-adaptor results answering comparable SDM
   questions, or should they be presented as separate transfer experiments?
3. How should a global empirical-accuracy threshold be compared with the upstream
   SDM high-reliability policy when their support rules and statistical criteria
   differ? What matched sensitivity analysis would be appropriate?
4. How should the report interpret smaller coverage under a larger calibration
   budget, and what evidence would distinguish expected conservatism from a
   configuration problem?

Karim confirmed on October 29 that the team received feedback from Allen
Schmaltz. The specific recommendations and changes made in response remain to
be recorded. The questions above are follow-up topics based on completed clean
outputs; they do not establish what Allen said or authorize changes to the
paused campaign.

## 6. Remaining results and final conclusion

The planned 20-epoch CIFAR-10 and in-distribution SVHN experiments remain
open. Section 3.10 reports the audited one-epoch results. EMNIST is verified
and included. The completed CIFAR-100-C and SVHN far-OOD audit supplies the
frozen-rule coverage, admitted precision, and OOD admission counts for the
two existing CIFAR-100 checkpoints. The [analysis plan](experiment-design.md#results-tables-and-figure-plan)
records the remaining experiments.

Temperature scaling lowers ECE and NLL on the completed clean tasks. Identity
SDM can select high-precision predictions on some ten-class CIFAR-100 subsets,
with limited coverage. The cascade comparison found small accuracy differences
and no consistent streaming latency advantage over equally batched ConvNeXt.
The PathMNIST center-shift results show that the choice of standalone
backbone can outweigh the choice of confidence router. Selective precision,
full-coverage accuracy, and end-to-end latency measure separate outcomes.
The full CIFAR shift results separate score ranking from frozen admission.
Class-specific calibration recovered useful subsets under many corruptions,
with glass blur exposing errors shared by both tested backbones. The archived
redraws likewise showed that high admitted precision can coexist with coverage
that depends on the chosen calibration examples. The findings are conditional
on the tested checkpoints, corruption grid, and out-of-distribution populations.

## Reproducibility appendix

The published evidence can be checked from a repository checkout using
`python -m unittest discover -s tests -p test_published_sdm_evidence.py`.
This reconciles published counts and tradeoffs and checks the format of the
recorded source hashes. Rebuilding the outputs from their original inputs
uses the receipt-specific commands below.

The PathMNIST figure and headline counts can be rebuilt from committed
prediction and timing summaries with no dataset or checkpoints. The collector
reconciles cascade counts, re-computes timing percentiles from the compressed
per-request exports, and records each input hash.

```bash
python scripts/collect_pathmnist_paper_evidence.py \
  --output /tmp/pathmnist-paper-evidence.json --plot /tmp/pathmnist-paper-evidence.png
python -m unittest discover -s tests -p test_published_pathmnist_evidence.py
```

Figure 7 uses the committed [calibration-redraw evidence](assets/archived-calibration-redraws.json).
Rebuild it without the archived checkpoints:

```bash
MPLBACKEND=Agg python scripts/plot_archived_calibration_redraws.py \
  --output /tmp/archived-calibration-coverage.png
```

The [November 29 cascade evidence](assets/cifar-cascade-2026-11-29.json) binds
the aggregate rows to six source receipt hashes. The
[collector](../scripts/collect_cascade_paper_evidence.py) rebuilds the JSON and
Figure 4 from the screened subset receipt, the calibration-frozen routing audit,
the prefilled latency sweep and the three streaming runs. The methods, commands
and accepted input receipts are recorded in the linked PRs.
[Subset experiments](https://github.com/Catpockets/sdm-vision-reliability/pull/36) ·
[Cascade accuracy](https://github.com/Catpockets/sdm-vision-reliability/pull/37) ·
[Prefilled latency](https://github.com/Catpockets/sdm-vision-reliability/pull/38) ·
[Streaming latency](https://github.com/Catpockets/sdm-vision-reliability/pull/39)

The [paired queue evidence](assets/cifar-paired-queue-evidence.json) audits
20,160 aligned requests per run and records per-draw and pooled timings. The
[collector](../scripts/collect_paired_queue_evidence.py) verifies the two
`streaming.json` reports against their `requests.csv` exports.

```bash
python scripts/collect_paired_queue_evidence.py \
  --runs /path/to/original-run /path/to/lower-load-repeat \
  --output /path/to/cifar-paired-queue-evidence.json
```

The [reserve-sweep evidence](assets/cifar-reserve-sweep-evidence.json) publishes
accuracy and deadline counts from two live sweeps. To regenerate it, run the
deadline audit on each saved benchmark directory, then pass both audit
receipts to the [collector](../scripts/collect_reserve_paper_evidence.py).

```bash
python scripts/audit_queue_deadlines.py --run /path/to/initial --output /path/to/initial-audit.json
python scripts/audit_queue_deadlines.py --run /path/to/repeat --output /path/to/repeat-audit.json
python scripts/collect_reserve_paper_evidence.py \
  --audits /path/to/initial-audit.json /path/to/repeat-audit.json \
  --output /path/to/cifar-reserve-sweep-evidence.json
```

The [expired-batch evidence](assets/cifar-expired-score-evidence.json) records
two matched 180-arrivals/s runs, a 360-arrivals/s stress run, and a separate
benchmark on identical batches with fallback disabled. Use the
[collector](../scripts/collect_expired_score_paper_evidence.py) with the three
`streaming.json` reports and the paired CSV emitted by
`scripts/benchmark_expired_score_cost.py`.

```bash
python scripts/collect_expired_score_paper_evidence.py \
  --runs /path/to/initial/streaming.json /path/to/repeat/streaming.json /path/to/stress/streaming.json \
  --direct-pairs /path/to/forced-expiry-pairs.csv --output /path/to/cifar-expired-score-evidence.json
```

The [eligible-only scoring evidence](assets/cifar-eligible-score-evidence.json)
records the mixed-batch timings and the live sweeps. Generate the
paired CSV from `scripts/benchmark_expired_score_cost.py` using
`--sizes 8 --eligible-counts 1 4 7`. Repeat with `--compare-suffix` for the
contiguous cases. The [collector](../scripts/collect_eligible_score_paper_evidence.py)
reads both CSV files and the three live reports.

```bash
python scripts/collect_eligible_score_paper_evidence.py \
  --runs /path/to/initial/streaming.json /path/to/repeat/streaming.json /path/to/suffix/streaming.json \
  --direct-pairs /path/to/mixed-expiry-pairs.csv --suffix-pairs /path/to/suffix-pairs.csv \
  --output /path/to/cifar-eligible-score-evidence.json
```

The [corruption evidence](assets/cifar-corruption-evidence.json) records source
receipt hashes, the frozen noise cutoff, and draw-level and pooled counts. The
[collector](../scripts/collect_corruption_paper_evidence.py) reconciles the
unguarded accuracy and call counts across the allocation and guard reports,
then rebuilds the companion data and Figure 5.

```bash
python scripts/collect_corruption_paper_evidence.py \
  --allocation /path/to/combined-allocation/audit.json \
  --frozen-guard /path/to/original-guard/frozen-guard.json \
  --guards /path/to/original-guard/guard.json /path/to/transfer-guard/guard.json \
  --output /path/to/cifar-corruption-evidence.json \
  --figure /path/to/cifar-corruption-evidence.png
```

The [evidence snapshot](assets/clean-results-2026-10-20.json) records the UTC cutoff,
completed/pending inventory, exact checkpoint hashes, metric-definition version,
calibration tracks, aggregate values, per-image-derived admission counts/intervals,
and hashes of the supporting artifacts. Source files are identified relative to
the campaign root so the evidence can be audited without committing raw predictions,
images or checkpoints. New full-run outputs must not silently change this dated
snapshot; update the report deliberately when the remaining evidence is verified.

The scientific campaign is bound to source revision
`782d99ac9e17f38b06e256ced6f58dda2006d0fc`. Later checkpoint-runtime fixes in the
review branches do not retroactively alter that run. Raw/temperature accuracy,
NLL, Brier and ECE were recomputed from the saved evaluation outputs and fitted
temperatures. Native SDM metric rows were reconciled to their exported tables;
SDM test identities, admission counts and Wilson intervals were checked against
per-image masks. This is evidence reconciliation, not an independent replication
of the full SDM fit or a significance test between methods.

For a reproduced campaign directory, collect completed benchmark evidence with:

```bash
python scripts/collect_experiment_results.py --campaign /path/to/campaign \
  --output-dir /path/to/results
```

When matched runs finish, add their two directories using `--shift-dirs` as shown
in the [matched-evaluation guide](matched-shift-evaluation.md). Keep comparison
groups and evaluation populations separate before updating Tables 1–3 or adding
new conclusions. The manuscript's rounded table cells are derived from the
snapshot's full-precision values; percentages multiply stored rates by 100.

The October 29 EMNIST addition has an independent provenance record rather than
changing the October 20 snapshot. It includes checkpoint and supporting-file
hashes, exact population counts, split checks, native exports, recomputed metrics,
SDM admissions and the new calibration-selected global baselines. Ranking checks
restore the original score dtype and use `1 - confidence`, preserving the
original tied-score groups; rounded temperature metadata is not substituted for
saved per-image scores when auditing the native ranking tables.

Reproduce this saved-output verification and Figure 1 while the campaign is paused:

```bash
python scripts/verify_emnist_evidence.py --campaign /path/to/campaign \
  --output /path/to/emnist-evidence.json --figure /path/to/emnist-clean.png
```

The script reads the campaign and writes only the requested evidence/figure paths.
It does not fit a model, score embeddings, restart a supervisor or edit campaign
status. Full SDM probability reconstruction and teammate-run artifact reconciliation
remain outside this verification. The dated JSON and figure are aggregate evidence;
raw images, per-image predictions and checkpoints remain outside Git.

Reproduce the five-task offline analysis and error figures from prepared local
caches (downloads are disabled):

```bash
python scripts/analyze_saved_clean_results.py --campaign /path/to/campaign \
  --cache /path/to/prepared-cache --output /path/to/clean-analysis
```

The [research progress presentation](../presentations/sdm-research-progress.pptx)
uses these verified clean findings, keeps ResNet and ConvNeXt populations separate,
and identifies unfinished shift/OOD work. Sources and scope limitations accompany
its speaker notes. It is a progress deck, not a claim that all course deliverables
or experiments are complete.

The deck source is `scripts/build_research_progress.mjs`. Rebuild with the bundled
Node/Artifact Tool runtime, setting `ARTIFACT_TOOL_MODULE`,
`PRESENTATIONS_SKILL_DIR` and `RUNTIME_PYTHON` to the installed runtime locations.
It accepts a private build directory and a new PPTX output path as arguments,
renders all slides and runs the presentation finalizer. The native ECE chart uses
two-decimal percentage values for portable editable chart workbooks; full-precision
values remain in the evidence JSON and the slide source notes identify its hash.
