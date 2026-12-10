# Class count and shared SDM coverage

Each color follows one dataset as the classifier gains output classes. The left panel measures the fraction of official in-subset test images admitted by shared SDM. The right panel measures top-1 accuracy across all those test images, including abstentions. The PNG filenames identify the number of calibration images per class.

## Experiment

- Start with torchvision's ImageNet-1K ConvNeXt-Tiny V1 weights. Freeze the backbone and its final normalization layer. Resize each image to 96 × 96 with bicubic interpolation, orient EMNIST upright, expand grayscale to three channels, and use ImageNet normalization.
- Use five class-order seeds, 3501 through 3505. Each seed gives a nested sequence of 2, 3, 4, 5, 10 and, where available, 25 classes. Draws can overlap. When a dataset has only ten classes, all draws reach the identical full ten-class task.
- From the official training split, sample 375 training/reference and 100 disjoint calibration examples per class with a fixed per-class seed. The 25-example calibration track uses the first 25 of those 100. Training and calibration image identities stay fixed as classes are added.
- Train a fresh linear head per distinct subset using full-batch AdamW, learning rate 0.01, weight decay 0.01, 100 updates and initialization seed 42. Fit the shared SDM rule on calibration data at a 0.95 target. Evaluate on every official test image from the selected classes.
- Average the five draw-level proportions equally. The CSV includes sample standard deviations across draws and mean paired changes in percentage points versus two classes. These draws measure sensitivity to class selection with a fixed training recipe.
- The earlier full-dataset slide and CIFAR-only fine-tuning campaign used different training protocols. Report these frozen-backbone measurements as a new experiment.

## Reproduction

With the training requirements installed, the five official datasets in the benchmark cache and the torchvision weights available, run from the repository root:

```bash
OMP_NUM_THREADS=2 python experiments/dataset_class_count.py
MPLBACKEND=Agg python scripts/plot_dataset_class_count.py
```

The experiment accepts a cache root via `--cache`. The figure script reads `draws.json`; each record contains the dataset, class IDs, draw seed, calibration budget, test denominator, admitted count, correct predictions and correct admitted predictions.
