"""Audit exact CIFAR-100 development/test pixel overlap in the class-count trials."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR100

from run_class_count_campaign import CLASS_COUNTS, class_ids
from random_subset_experiments import split_indices
from shift_metrics import fingerprint


def exact_matches(development, test):
    test_indices_by_pixels = defaultdict(list)
    for test_index, image in enumerate(test):
        test_indices_by_pixels[image.tobytes()].append(test_index)
    return [(development_index, test_index)
            for development_index, image in enumerate(development)
            for test_index in test_indices_by_pixels.get(image.tobytes(), ())]


def selected_test_indices(matches, selected_classes):
    """Both labels must be in the trial for the development copy to be used."""
    classes = set(selected_classes)
    return sorted({match['test_index'] for match in matches
                   if match['development_class'] in classes and match['test_class'] in classes})


def audit(data_root):
    development = CIFAR100(data_root, train=True, download=False)
    test = CIFAR100(data_root, train=False, download=False)
    if (not np.array_equal(np.bincount(development.targets), np.full(100, 500))
            or not np.array_equal(np.bincount(test.targets), np.full(100, 100))):
        raise ValueError('Expected the complete official CIFAR-100 class populations')

    # The campaign seeds its split per class, so roles are invariant across draws.
    splits = split_indices(development.targets, np.arange(100))
    development_roles = {int(index): role for key, role in (
        ('train', 'training_reference'), ('validation', 'validation'),
        ('enlarged', 'enlarged_calibration_only'), ('standard', 'both_calibration_tracks'),
    ) for index in splits[key]}
    matches = [
        {'development_index': src, 'test_index': dst, 'development_class': development.targets[src],
         'test_class': test.targets[dst], 'development_role': development_roles[src]}
        for src, dst in exact_matches(development.data, test.data)
    ]
    affected_trials = []
    for count in CLASS_COUNTS:
        for trial in range(1, 6):
            indices = selected_test_indices(matches, class_ids(trial, count))
            if indices:
                affected_trials.append({'class_count': count, 'trial': trial, 'test_examples': 100 * count,
                                        'test_indices_with_development_copy': indices})

    return {
        'protocol': 'nested_class_count_v1',
        'source_sha256': {split: fingerprint(data_root / CIFAR100.base_folder / split)
                          for split in ('train', 'test')},
        'trials_examined': 5 * len(CLASS_COUNTS),
        'development_test_matches': matches,
        'affected_trials': affected_trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True, help='Directory containing cifar-100-python.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.data_root.expanduser()), indent=2) + '\n')


if __name__ == '__main__':
    main()
