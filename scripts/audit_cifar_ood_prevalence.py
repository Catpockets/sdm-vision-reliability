"""Reproduce 95% precision prevalence limits from the frozen CIFAR-100 audits."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


ASSETS = Path(__file__).resolve().parents[1] / 'docs' / 'assets'
SOURCES = (
    ('CIFAR-10', 'cifar10', 'cifar10'),
    ('SVHN', 'svhn', 'svhn'),
    ('Fashion-MNIST', 'fashion-ood', 'fashion_mnist'),
)
POLICIES = (
    ('shared_sdm', 'Shared SDM'),
    ('class_specific_sdm', 'Class-specific SDM'),
    ('class_matched_temperature', 'Class-matched temperature'),
    ('global_temperature', 'Global temperature'),
)
TARGET = Fraction(19, 20)


def prevalence_limit(clean_total, clean_admitted, clean_correct, ood_total, ood_admitted):
    """Return the exact upper bound, or None when no mixture meets the target."""
    if not (0 <= clean_correct <= clean_admitted <= clean_total and clean_total > 0
            and 0 <= ood_admitted <= ood_total and ood_total > 0):
        raise ValueError('Invalid clean or OOD admission counts')
    headroom = (clean_correct - TARGET * clean_admitted) / clean_total
    if not clean_admitted or headroom < 0:
        return None
    if not ood_admitted:
        # At an entirely OOD mixture, zero admitted predictions leave precision undefined.
        return Fraction(1)
    return headroom / (headroom + TARGET * Fraction(ood_admitted, ood_total))


def audit(assets):
    provenance = {
        'verified_grid_sha256': 'cifar-convnext-complete-grid.json',
        'class_specific_report_sha256': 'cifar100-class-specific-shift.json',
    }
    expected = {key: sha256((assets / filename).read_bytes()).hexdigest()
                for key, filename in provenance.items()}
    clean_counts = {}
    limits = {key: [] for key, _ in POLICIES}
    for label, filename, population in SOURCES:
        receipt = json.loads((assets / f'cifar100-class-specific-{filename}.json').read_text())
        if any(receipt[key] != digest for key, digest in expected.items()):
            raise ValueError(f'{label} receipt has different checkpoint evidence')
        policies = receipt['tracks']['enlarged_100']['frozen']
        for key, _ in POLICIES:
            clean = policies[key]['clean']
            counts = receipt['clean_examples'], clean['admitted'], clean['correct_admitted']
            if clean_counts.setdefault(key, counts) != counts:
                raise ValueError(f'{label} receipt has different clean counts for {key}')
            limits[key].append(prevalence_limit(
                *counts, receipt[f'{population}_examples'], policies[key][f'{population}_false_admissions'],
            ))
    return [(label, clean_counts[key], limits[key]) for key, label in POLICIES]


def format_limit(limit):
    if limit is None:
        return '—'
    if limit == 1:
        return '<100%'
    return f'{float(limit):.2%}'


if __name__ == '__main__':
    print('| Frozen policy | Clean correct / admitted | CIFAR-10 | SVHN | Fashion-MNIST |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for name, (_, admitted, correct), limits in audit(ASSETS):
        print(f'| {name} | {correct:,} / {admitted:,} | ' + ' | '.join(map(format_limit, limits)) + ' |')
