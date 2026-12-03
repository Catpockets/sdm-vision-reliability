"""Reproducible CIFAR-100 subset selection and precision reporting (issue #35)."""
import json
from pathlib import Path

import numpy as np

SELECTION_SEEDS = (3501, 3502, 3503, 3504, 3505)
PROTOCOL = 'random10_v1'


def selected_classes(trial):
    if trial not in range(1, 6):
        raise ValueError('trial must be 1 through 5')
    return np.sort(np.random.default_rng(SELECTION_SEEDS[trial - 1]).choice(100, 10, replace=False))


def freeze_manifest(root):
    """Write all draws before fitting, never search for a successful draw."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {'protocol': PROTOCOL, 'selection_seeds': list(SELECTION_SEEDS),
                'draws': {str(i): selected_classes(i).tolist() for i in range(1, 6)}}
    path = root / 'selection_manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError('Selection manifest differs. Use a new campaign root.')
    else:
        with path.open('x') as stream:
            json.dump(manifest, stream, indent=2)
    return manifest


class SelectedClasses:
    """Keep original dataset indices, expose remapped labels for the selected classes.

    Excluded indices are deliberately inaccessible. DataLoaders must use the
    selected split indices, never this full-length wrapper directly.
    """
    def __init__(self, base, classes):
        self.base = base
        self.transform = getattr(base, "transform", None)
        self.original_class_ids = np.asarray(classes, dtype=np.int64)
        if not 2 <= len(self.original_class_ids) <= 100 or len(np.unique(classes)) != len(classes) or min(classes) < 0 or max(classes) >= 100:
            raise ValueError('Expected 2–100 unique CIFAR-100 class IDs')
        mapping = np.full(100, -1, dtype=np.int64)
        mapping[self.original_class_ids] = np.arange(len(classes))
        self.targets = mapping[np.asarray(base.targets)]
        self.classes = [base.classes[c] for c in self.original_class_ids]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        label = int(self.targets[index])
        if label < 0:
            raise IndexError('Excluded class requested')
        image, _ = self.base[index]
        return image, label


def split_indices(targets, original_classes, *, seed=42, smoke=False):
    """Overlapping classes keep identical splits in different trials."""
    targets = np.asarray(targets)
    parts = {k: [] for k in ('train', 'validation', 'standard', 'enlarged')}
    val, small, large = (1, 1, 2) if smoke else (25, 25, 100)
    for local, original in enumerate(original_classes):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(original)]))
        indices = rng.permutation(np.flatnonzero(targets == local))
        if len(indices) < val + large + 2:
            raise ValueError(f'Not enough images for class {original}')
        parts['validation'].extend(indices[:val])
        parts['standard'].extend(indices[val:val + small])
        parts['enlarged'].extend(indices[val:val + large])
        train = indices[val + large:]
        parts['train'].extend(train[:2] if smoke else train)
    return {name: np.asarray(values, dtype=np.int64) for name, values in parts.items()}


def precision_threshold(confidence, correct, target=.95):
    """Largest calibration prefix meeting target, accepting whole score ties."""
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=bool)
    if not len(confidence):
        return float('inf')
    order = np.argsort(-confidence, kind='stable')
    scores = confidence[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    eligible = ends[np.cumsum(correct[order])[ends] / (ends + 1) >= target]
    return float(scores[eligible[-1]]) if len(eligible) else float('inf')


def precision_record(labels, predictions, admitted):
    labels, predictions, admitted = np.asarray(labels), np.asarray(predictions), np.asarray(admitted, dtype=bool)
    n = len(labels)
    count = int(admitted.sum())
    hits = int(((labels == predictions) & admitted).sum())
    p = hits / count if count else float('nan')
    # Descriptive Wilson interval, conditional on the frozen rule. Not a
    # simultaneous guarantee across five overlapping class subsets.
    if count:
        z = 1.959963984540054
        center = (p + z*z/(2*count)) / (1 + z*z/count)
        half = z*np.sqrt(p*(1-p)/count + z*z/(4*count*count))/(1+z*z/count)
        low, high = max(0., min(p, center-half)), min(1., max(p, center+half))
    else:
        low = high = float('nan')
    return {'precision': p, 'precision_low': low, 'precision_high': high,
            'coverage': count/n if n else 0., 'admitted': count,
            'correct_admitted': hits, 'test_examples': n,
            'micro_recall': hits/n if n else float('nan')}


METHODS = ('softmax_full', 'temperature_25_target95', 'temperature_100_target95', 'sdm_25_hr', 'sdm_100_hr')
LABELS = ('Softmax, all images', 'Temperature 25, target 95%', 'Temperature 100, target 95%', 'SDM 25, HR', 'SDM 100, HR')


def plot_precision(table, output, *, title):
    """Keep zero coverage visible without misrepresenting undefined precision."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, layout='constrained')
    colors = plt.get_cmap('tab10').colors
    for j, (method, label) in enumerate(zip(METHODS, LABELS)):
        rows = table[table.method == method].sort_values('trial')
        x = rows.trial.to_numpy() + (j-2)*.14
        valid = rows.precision.notna().to_numpy()
        if valid.any():
            r = rows.iloc[np.flatnonzero(valid)]
            axes[0].errorbar(x[valid], r.precision, yerr=np.maximum(0., np.vstack([r.precision-r.precision_low, r.precision_high-r.precision])),
                             fmt='o', capsize=3, color=colors[j], label=label)
        else:
            axes[0].plot([], [], 'o', color=colors[j], label=label)
        axes[1].bar(x, rows.coverage, width=.12, color=colors[j])
        for xx, (_, row) in zip(x, rows.iterrows()):
            axes[1].annotate(str(int(row.admitted)), (xx, row.coverage), xytext=(0, 4), textcoords='offset points',
                             ha='center', fontsize=8, rotation=90)
            if np.isnan(row.precision):
                axes[0].annotate('none', (xx, .04), rotation=90, ha='center', color=colors[j], fontsize=9)
    axes[0].axhline(.95, color='grey', linestyle='--', linewidth=1)
    axes[0].set_ylabel('Micro precision (accepted accuracy)')
    axes[1].set_ylabel('Coverage; labels show admitted count')
    for ax in axes:
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.2)
    trials = sorted(table.trial.unique())
    axes[1].set_xticks(trials, [f'Trial {i}' for i in trials])
    axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=2, fontsize=9)
    fig.suptitle(title + '\n95% descriptive Wilson intervals; “none” = no admissions')
    fig.savefig(output, dpi=160)
    return fig


def aggregate_campaign(root, mode='benchmark'):
    import pandas as pd
    if mode not in ("benchmark", "smoke"):
        raise ValueError("mode must be benchmark or smoke")
    root = Path(root)
    freeze_manifest(root)
    results, status = [], []
    identities = []
    for trial in range(1, 6):
        folder = root / f'trial_{trial:02d}' / mode
        metadata = folder / 'experiment_metadata.json'
        if not metadata.exists():
            status.append({'trial': trial, 'status': 'failed' if (folder/'failure.json').exists() else 'missing/incomplete'})
            continue
        record = json.loads(metadata.read_text())
        if record['class_ids'] != selected_classes(trial).tolist() or record['config']['run_mode'] != mode or record['protocol'] != PROTOCOL:
            raise ValueError(f'Trial {trial} has incompatible provenance')
        identity = {k:v for k,v in record['config'].items() if k not in ('trial', 'selection_seed', 'selected_class_ids')}
        identities.append(identity)
        if any(other != identities[0] for other in identities):
            raise ValueError('Training configurations differ across trials; use a consistent campaign')
        table = pd.read_csv(folder/'precision_summary.csv')
        if len(table) != len(METHODS) or set(table.method) != set(METHODS) or not (table.trial == trial).all():
            raise ValueError(f'Trial {trial} has an incomplete precision table')
        results.append(table)
        status.append({'trial': trial, 'status': 'complete' if mode == 'benchmark' else 'smoke only'})
    return (pd.concat(results, ignore_index=True) if results else pd.DataFrame(), pd.DataFrame(status))
