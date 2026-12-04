"""Audit exact CIFAR-100 development/test pixel overlap in the class-count trials."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR100

from run_class_count_campaign import CLASS_COUNTS, class_ids, verified_precision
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


def replay_sensitivity(campaign_root, affected_trials):
    metrics = ('test_examples', 'admitted', 'correct_admitted', 'coverage', 'precision')
    results = []
    for row in affected_trials:
        count, trial = row['class_count'], row['trial']
        folder = campaign_root / f'K_{count:02d}' / f'trial_{trial:02d}' / 'benchmark'
        receipt = folder / 'experiment_metadata.json'
        if not receipt.is_file():
            status = 'failed' if (folder / 'failure.json').is_file() else 'missing/incomplete'
            results.append({**row, 'status': status})
            continue

        metadata = json.loads(receipt.read_text())
        classes = class_ids(trial, count)
        if (metadata['protocol'] != 'nested_class_count_v1' or metadata['status'] != 'complete_benchmark'
                or metadata['config']['run_mode'] != 'benchmark' or metadata['trial'] != trial
                or metadata['class_ids'] != classes.tolist()):
            raise ValueError(f'Expected a completed affected-trial benchmark: {receipt}')

        table = verified_precision(folder, trial, classes, 'benchmark',
                                   exclude_test_indices=row['test_indices_with_development_copy'])
        methods = {}
        for record in table.to_dict(orient='records'):
            methods[record['method']] = {
                cohort: {key: None if np.isnan(record[prefix + key]) else record[prefix + key] for key in metrics}
                for cohort, prefix in (('full_test', ''), ('screened_test', 'screened_'))
            }
        sources = (receipt.name, 'test_outputs.npz', 'test_individual_results_full.csv.gz', 'precision_summary.csv')
        results.append({**row, 'status': 'complete', 'methods': methods,
                        'artifact_sha256': {name: fingerprint(folder / name) for name in sources}})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True, help='Directory containing cifar-100-python.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--campaign-root', type=Path,
                        help='Replay saved full-run decisions for the affected trials in this campaign directory.')
    args = parser.parse_args()
    evidence = audit(args.data_root.expanduser())
    if args.campaign_root is not None:
        campaign_root = args.campaign_root.expanduser()
        if not campaign_root.is_dir():
            parser.error(f'Campaign directory does not exist: {campaign_root}')
        evidence['precision_sensitivity'] = replay_sensitivity(campaign_root, evidence['affected_trials'])
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
