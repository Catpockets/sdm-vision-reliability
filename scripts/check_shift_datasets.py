"""Check the cached CIFAR-100, CIFAR-100-C, and SVHN loaders without a model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

from evaluate_matched_shift import CORRUPTIONS, CorruptionSlice, convnext_transform, read_arrays, validate_splits


def check_convnext_splits(splits, labels):
    sizes = {"train": 37_500, "validation": 2_500, "standard": 2_500, "enlarged": 10_000}
    for name, size in sizes.items():
        ids = splits[name]
        if (ids.shape != (size,) or not np.issubdtype(ids.dtype, np.integer)
                or np.any((ids < 0) | (ids >= len(labels)))):
            raise ValueError(f"Unexpected indices for {name}")
        counts = np.bincount(labels[ids], minlength=100)
        if not np.array_equal(counts, np.full(100, size // 100)):
            raise ValueError(f"Unexpected class balance for {name}")
    validate_splits({name: splits[name] for name in sizes})
    return sizes


def check_loader(loader, labels, *, count, classes):
    if len(loader) != count or labels.shape != (count,) or not np.array_equal(np.unique(labels), np.arange(classes)):
        raise ValueError("Unexpected dataset size or label range")
    positions = (0, count - 1)
    shape = (3, 224, 224)
    for index in positions:
        image, label = loader[index]
        if (tuple(image.shape) != shape or image.dtype != torch.float32
                or not torch.isfinite(image).all() or label != labels[index]):
            raise ValueError(f"Invalid model input or label at sample {index}")
    return {"examples": count, "label_range": [int(labels.min()), int(labels.max())],
            "model_input_shape": list(shape), "samples_checked": len(positions)}


def run(data_root, split_indices):
    transform = convnext_transform()
    cifar_root = data_root / "cifar100"
    development = datasets.CIFAR100(cifar_root, train=True, download=False, transform=transform)
    clean = datasets.CIFAR100(cifar_root, train=False, download=False, transform=transform)
    svhn = datasets.SVHN(data_root / "datasets" / "svhn", split="test", download=False, transform=transform)
    development_labels, clean_labels = np.asarray(development.targets), np.asarray(clean.targets)
    report = {
        "cifar100_development": check_loader(development, development_labels, count=50_000, classes=100),
        "cifar100_development_splits": check_convnext_splits(read_arrays(split_indices), development_labels),
        "cifar100_official_test": check_loader(clean, clean_labels, count=10_000, classes=100),
        "svhn_far_ood_test": check_loader(svhn, svhn.labels, count=26_032, classes=10),
        "cifar100c": [],
    }
    for name in CORRUPTIONS:
        for severity in range(1, 6):
            loader = CorruptionSlice(data_root / "CIFAR-100-C", name, severity, transform)
            if not np.array_equal(loader.labels, clean_labels):
                raise ValueError(f"Corruption labels disagree with CIFAR-100 test at {name}, severity {severity}")
            checked = check_loader(loader, loader.labels, count=10_000, classes=100)
            report["cifar100c"].append({"corruption": name, "severity": severity, **checked})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-indices", type=Path, required=True,
                        help="Notebook 04 full ConvNeXt split_indices.npz")
    args = parser.parse_args()
    print(json.dumps(run(args.data_root, args.split_indices), indent=2))


if __name__ == "__main__":
    main()
