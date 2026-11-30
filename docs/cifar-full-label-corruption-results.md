# Full-label CIFAR-100-C results for three corruption families

## Results

The calibration-frozen temperature confidence gates could admit many wrong
predictions under severe Gaussian noise. Among the 10,000 images at severity 5,
the fine-label ResNet admitted 4,428 and classified 261 correctly (5.89%).
The enlarged ConvNeXt rule admitted 3,547 and classified 599 correctly (16.89%).
ConvNeXt's clean temperature rule had admitted 8,488 official test images
at 95.11% observed precision. The same rule reached 95.29% under mild
contrast change before falling below target at severity 2.

The frozen SDM policies admitted no images in any of the tested slices.
For ConvNeXt at 100 calibration labels per class, SDM had lower
risk-coverage area than temperature at contrast severities 1–4.
Temperature had lower area at contrast severity 5 and at every Gaussian
noise and JPEG compression severity. Both scores rank errors from the
same ConvNeXt predictions. At 25 calibration labels per class, temperature
had lower area in all 15 slices.

![Full-coverage and temperature-admitted accuracy for Gaussian noise, contrast, and JPEG compression](assets/cifar-corruption-full-label.png)

The lower panels show precision among the images each calibration-frozen
temperature gate admitted. Each operating point has its own admission
count in the report. The horizontal line marks the 95% calibration target.

## Evaluation

Both completed seed-42 checkpoints were evaluated on all 10,000 official
test images in each of 15 CIFAR-100-C slices. The slice grid covers Gaussian
noise, contrast, and JPEG compression at severities 1–5. The same base
images recur across families and severities, so the slices are paired
conditions. The audit checks every slice against the official test
indices and labels.

The models and rules use the original CIFAR training-derived calibration
artifacts. The report compares frozen admission coverage and accuracy
among admitted predictions, alongside full-coverage accuracy and error
ranking. The ConvNeXt clean reference is the same official test population.
The ResNet clean reference is its 2,500-image validation set, so the report
uses comparisons across severity on the corrupted test population for
that backbone.

## Reproduce

Run the [matched shift evaluator](matched-shift-evaluation.md) with the
completed benchmark checkpoint for each backbone and with
`--corruptions gaussian_noise contrast jpeg_compression --severities 1 2 3 4 5`.
Then run the audit on the two completed evaluation directories.

```bash
python scripts/audit_cifar_corruption_slices.py \
  --resnet /path/to/resnet-evaluation --convnext /path/to/convnext-evaluation \
  --cifar-test /path/to/cifar-100-python/test --output /path/to/new-summary.json \
  --plot /path/to/new-plot.png
```

The audit reconciles 210 policy rows across the 15 corrupted conditions
plus six ConvNeXt clean-reference rows. It verifies full and admitted
correctness, error AUROC, and grouped risk-coverage area against the raw
per-image exports. The [complete report](assets/cifar-corruption-full-label.json)
records the checkpoints and artifact hashes.
