"""Class-count plotting for a single explicitly identified SDM protocol (#97)."""
from pathlib import Path

import numpy as np

from random_subset_experiments import SELECTION_SEEDS

CLASS_COUNTS = (2, 3, 4, 5, 10, 25)


def class_count_summary(records, expected_trials=5):
    """Do not report a complete mean when trials are missing or duplicated."""
    import pandas as pd
    if records.duplicated(['class_count', 'trial']).any():
        raise ValueError('Duplicate class-count/trial records')
    rows = []
    for count in CLASS_COUNTS:
        group = records.loc[records.class_count == count]
        if not group.trial.isin(range(1, expected_trials+1)).all():
            raise ValueError('Unexpected trial ID')
        complete = len(group) == expected_trials
        coverage = group.coverage.to_numpy()
        precision = group.precision.dropna().to_numpy()
        rows.append({'class_count': count, 'completed_trials': len(group),
                     'mean_coverage': float(coverage.mean()) if complete else np.nan,
                     'sd_coverage': float(coverage.std(ddof=1)) if complete else np.nan,
                     'mean_precision_among_nonempty_trials': float(precision.mean()) if complete and len(precision) else np.nan,
                     'nonempty_trials': int(len(precision))})
    return pd.DataFrame(rows)


def plot_class_count(records, output, *, protocol_label):
    """Scatter trial outcomes, line means, and sample-SD error bars like reference."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    summary = class_count_summary(records)
    fig, ax = plt.subplots(figsize=(9, 6), layout='constrained')
    colors = plt.get_cmap('tab10').colors
    for trial, seed in enumerate(SELECTION_SEEDS, start=1):
        group = records.loc[records.trial == trial].sort_values('class_count')
        ax.scatter(group.class_count, group.coverage, color=colors[trial-1], alpha=.6,
                   s=35, label=f'CIFAR-100 subset (seed {seed})', zorder=2)
    means = summary.mean_coverage.to_numpy()
    sd = summary.sd_coverage.to_numpy()
    ax.errorbar(summary.class_count, means,
                yerr=np.vstack([np.minimum(sd, means), np.minimum(sd, 1-means)]),
                color='#1d4d70', fmt='o-', capsize=4, linewidth=2,
                label='Mean ± 1 SD (5 trials)', zorder=3)
    for row in summary.itertuples():
        if row.completed_trials < 5:
            ax.annotate(f'{row.completed_trials}/5 complete', (row.class_count, .02),
                        rotation=90, fontsize=8, ha='center')
    ax.set(title=f'Admission at α ≥ 0.95\n{protocol_label}', xlabel='Number of classes',
           ylabel='Mean test coverage (%)', xticks=CLASS_COUNTS, xlim=(1,26), ylim=(-.025,1.04))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.15)
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(Path(output), dpi=180)
    return fig, summary
