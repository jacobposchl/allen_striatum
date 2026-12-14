"""Descriptive spike counts and exact retention fractions for paired model evaluation."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONDITIONS = ('left_reward', 'right_reward', 'left_omission', 'right_omission')
COLORS = ('#3274a1', '#e08a32', '#3c956b', '#9564ad')
PERCENTILES = (25, 50, 60, 70, 75, 80, 90, 95, 99)


def run(cfg):
    source = Path(cfg.output) / 'neuron_trial_comparison'
    data = pd.read_csv(source / 'neuron_trial_errors.csv')
    counts = data.spike_count.to_numpy()
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError('Spike counts must be finite nonnegative integers')
    if data.duplicated(['stored_trial_index', 'unit_id']).any():
        raise ValueError('Duplicate neuron–trial pairs')
    output = source / 'spike_count_distributions'
    output.mkdir(exist_ok=True)
    percentile_rows, threshold_rows = [], []
    thresholds = (0, 1, 2, 3, 5, 10, 13, 20, 33, 55)
    for split in ('all', 'train', 'validation'):
        subset = data if split == 'all' else data[data.split == split]
        for condition in ('all', *CONDITIONS):
            group = subset if condition == 'all' else subset[subset.condition == condition]
            values = group.spike_count.to_numpy()
            # Empirical inverse CDF gives an observed integer count, not an interpolated count.
            quantiles = np.quantile(values, np.array(PERCENTILES) / 100, method='inverted_cdf')
            percentile_rows.append(dict(split=split, condition=condition, pairs=len(values),
                zero_spike_percent=100 * np.mean(values == 0),
                mean_spikes=values.mean(), max_spikes=values.max(),
                **{f'p{p}_spikes': q for p, q in zip(PERCENTILES, quantiles)}))
            for threshold in thresholds:
                retained = int(np.sum(values >= threshold))
                threshold_rows.append(dict(split=split, condition=condition,
                    minimum_spikes=threshold, minimum_rate_hz=threshold / 3.5,
                    retained_pairs=retained, total_pairs=len(values),
                    retained_percent=100 * retained / len(values)))
    percentiles = pd.DataFrame(percentile_rows)
    retention = pd.DataFrame(threshold_rows)
    percentiles.to_csv(output / 'spike_count_percentiles.csv', index=False)
    retention.to_csv(output / 'spike_count_threshold_retention.csv', index=False)

    edges = [-.5, .5, 1.5, 2.5, 3.5, 4.5, 5.5, 10.5, 20.5, 50.5, 100.5, np.inf]
    labels = ['0', '1', '2', '3', '4', '5', '6–10', '11–20', '21–50', '51–100', '101+']
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    fig.subplots_adjust(top=.83, bottom=.16, left=.075, right=.98, wspace=.12, hspace=.27)
    for ax, condition, color in zip(axes.flat, CONDITIONS, COLORS):
        values = data.loc[data.condition == condition, 'spike_count'].to_numpy()
        frequency, _ = np.histogram(values, bins=edges)
        heights = frequency / len(values) * 100
        ax.bar(np.arange(len(labels)), heights, color=['#999999', *([color] * (len(labels) - 1))])
        for x, y in enumerate(heights):
            ax.text(x, y + .65, f'{y:.1f}', ha='center', fontsize=9)
        row = percentiles[(percentiles.split == 'all') & (percentiles.condition == condition)].iloc[0]
        ax.text(.98, .93, f'Median: {row.p50_spikes:g} spikes\n'
                f'75th percentile: {row.p75_spikes:g}\n90th percentile: {row.p90_spikes:g}',
                ha='right', va='top', transform=ax.transAxes, fontsize=11)
        ax.set_title(f'{condition.replace("_", " · ").title()} · {len(values):,} pairs', fontsize=14)
        ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=35, ha='right')
        ax.set_ylim(0, 47)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.16)
    fig.suptitle('December 10 · Spikes per neuron–trial pair', fontsize=21, y=.98)
    fig.text(.5, .91, f'All {len(data):,} pairs · −0.5 to +3 s from lick-bout onset · training + held-out trials',
             ha='center', fontsize=12)
    fig.supxlabel('Observed spikes in the 3.5-second trial window', y=.06, fontsize=13)
    fig.supylabel('Neuron–trial pairs within condition (%)', x=.015, fontsize=13)
    fig.text(.5, .015, 'Bars show percent of pairs in each labeled count range; ranges above 5 are grouped. '
             'Zero-spike pairs are included.', ha='center', fontsize=10)
    fig.savefig(output / 'spike_count_distributions.png', dpi=cfg.dpi, facecolor='white')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 7))
    fig.subplots_adjust(top=.83, bottom=.17, left=.1, right=.96)
    maximum = int(counts.max())
    cutoffs = np.arange(maximum + 2)
    for condition, color in zip(CONDITIONS, COLORS):
        values = np.sort(data.loc[data.condition == condition, 'spike_count'].to_numpy())
        fraction = (len(values) - np.searchsorted(values, cutoffs, side='left')) / len(values) * 100
        ax.step(cutoffs, fraction, where='post', label=condition.replace('_', ' · ').title(), color=color, lw=2)
    for threshold, description in ((1, '≥1'), (5, '≥5'), (13, '≥13: pooled P75')):
        ax.axvline(threshold, color='#777777', ls=':', lw=1)
        ax.text(threshold, 103, description, ha='center', fontsize=10)
    ax.set_xscale('function', functions=(np.log1p, np.expm1))
    ticks = [v for v in (0, 1, 2, 3, 5, 10, 13, 20, 33, 55, 100, 200, 500, 1000) if v <= maximum]
    ax.set_xticks(ticks, labels=[str(v) for v in ticks])
    ax.set_xlim(0, maximum + 1)
    ax.set_ylim(0, 110)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.grid(alpha=.17)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper right')
    ax.set_xlabel('Minimum spikes required in the trial window (logarithmic spacing)', fontsize=12)
    ax.set_ylabel('Neuron–trial pairs retained (%)', fontsize=12)
    fig.suptitle('How many neuron–trial pairs would each cutoff retain?', fontsize=19, y=.97)
    fig.text(.5, .89, 'All trials · retain pairs with spike count ≥ threshold · no cutoff applied yet',
             ha='center', fontsize=12)
    fig.text(.5, .035, 'Pooled 75th percentile = 13 spikes. Ties mean percentile thresholds need not retain exactly 25%.',
             ha='center', fontsize=10)
    fig.savefig(output / 'spike_count_cutoff_retention.png', dpi=cfg.dpi, facecolor='white')
    plt.close(fig)
    print(percentiles[percentiles.split == 'all'].to_string(index=False))
    print(retention[(retention.split == 'all') & (retention.condition == 'all')].to_string(index=False))
    print(f'Saved figures and cutoff tables to {output}')
