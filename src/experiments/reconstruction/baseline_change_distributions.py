"""Observed signed and absolute mean-rate changes, before choosing a filtering threshold."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.experiments.reconstruction.spike_count_distributions import CONDITIONS, COLORS


def observed_changes(cfg):
    source = Path(cfg.source)
    settings = OmegaConf.load(source / 'config.yaml').data
    inventory = pd.read_csv(source / 'recordings.csv').iloc[0]
    session = str(inventory.session)
    trials = pd.read_csv(source / 'recordings' / session / 'trials.csv')
    units = pd.read_csv(source / 'recordings' / session / 'units.csv')
    pairs = pd.read_csv(Path(cfg.output) / 'neuron_trial_comparison/neuron_trial_errors.csv')
    anchors = trials.onset_s.to_numpy()
    baseline_counts = np.empty((len(trials), len(units)), dtype=np.int64)
    response_counts = np.empty_like(baseline_counts)
    with Recording(Path(inventory.source_path)) as recording:
        if recording.identity != inventory.source_identity:
            raise ValueError('Recording identity differs from the benchmark source')
        origin = float(recording.info['origin_s'])
        for column, unit in enumerate(units.itertuples()):
            spikes = recording.spikes(int(unit.source_unit_row)) - origin
            baseline_counts[:, column] = np.diff(np.searchsorted(spikes, anchors[:, None]
                + [settings.baseline_start_s, settings.baseline_stop_s], side='left'), axis=-1).ravel()
            response_counts[:, column] = np.diff(np.searchsorted(spikes, anchors[:, None]
                + [settings.response_start_s, settings.response_stop_s], side='left'), axis=-1).ravel()
    with np.load(source / 'cache' / f'{session}.npz') as cached:
        np.testing.assert_array_equal(response_counts, cached['counts'].sum(-1))
        stabilized = cached['baseline_hz'].copy()
    baseline_duration = settings.baseline_stop_s - settings.baseline_start_s
    response_duration = settings.response_stop_s - settings.response_start_s
    baseline = baseline_counts / baseline_duration
    prior = baseline[trials.split.eq('train').to_numpy()].mean(0)
    expected = (baseline_counts + settings.baseline_prior_s * prior) / (baseline_duration + settings.baseline_prior_s)
    np.testing.assert_allclose(stabilized, expected, rtol=2e-5, atol=2e-5)
    table = pd.DataFrame(dict(
        stored_trial_index=np.repeat(trials.stored_trial_index.to_numpy(), len(units)),
        unit_id=np.tile(units.id.to_numpy(), len(trials)),
        baseline_spike_count=baseline_counts.ravel(),
        response_spike_count=response_counts.ravel(),
        baseline_rate_hz=baseline.ravel(),
        response_rate_hz=response_counts.ravel() / response_duration,
        model_baseline_rate_hz=stabilized.ravel()))
    table['delta_rate_hz'] = table.response_rate_hz - table.baseline_rate_hz
    table['absolute_delta_rate_hz'] = table.delta_rate_hz.abs()
    table['delta_from_model_baseline_hz'] = table.response_rate_hz - table.model_baseline_rate_hz
    merged = pairs.merge(table, on=['stored_trial_index', 'unit_id'], how='left', validate='one_to_one')
    np.testing.assert_array_equal(merged.spike_count, merged.response_spike_count)
    assert len(merged) == len(trials) * len(units)
    assert merged.delta_rate_hz.notna().all()
    return merged


def distributions(data, split, output, dpi):
    selected = data if split == 'all' else data[data.split == 'validation']
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    fig.subplots_adjust(top=.82, bottom=.14, left=.085, right=.98, hspace=.27, wspace=.15)
    maximum = max(abs(data.delta_rate_hz.min()), abs(data.delta_rate_hz.max())) * 1.05
    for ax, condition, color in zip(axes.flat, CONDITIONS, COLORS):
        group = selected[selected.condition == condition]
        active = group[group.spike_count > 5]
        for subset, line_color, label in ((group, '#aaaaaa', 'All spike counts'),
                                         (active, color, '>5 spikes in trial')):
            values, frequencies = np.unique(subset.delta_rate_hz.to_numpy(), return_counts=True)
            ax.step(np.r_[-maximum, values, maximum], np.r_[0, frequencies.cumsum() / len(subset) * 100, 100],
                    where='post', color=line_color, lw=2.1, label=label)
        ax.axvline(0, color='#555555', lw=.8, ls='--')
        ax.axhline(50, color='#aaaaaa', lw=.8, ls=':')
        median = active.delta_rate_hz.median()
        ax.set_title(f'{condition.replace("_", " · ").title()}\n'
                     f'{len(group):,} total · {len(active):,} with >5 spikes · median Δ = {median:+.2f} Hz', fontsize=11)
        ax.set_xscale('symlog', linthresh=.5, linscale=.8)
        ax.set_xlim(-maximum, maximum)
        ticks = [v for v in (-100, -30, -10, -3, -1, 0, 1, 3, 10, 30, 100) if abs(v) < maximum]
        ax.set_xticks(ticks, labels=[str(v) for v in ticks])
        ax.set_ylim(0, 101)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, loc='upper left', fontsize=10)
    scope = 'All trials: training + held out' if split == 'all' else 'Held-out trials only'
    fig.suptitle('December 10 · Change in mean firing rate from baseline', fontsize=20, y=.98)
    fig.text(.5, .91, f'{scope} · ΔFR = trial-window mean rate − trial baseline rate', ha='center', fontsize=12)
    fig.supxlabel('ΔFR (Hz) · decrease ← 0 → increase', y=.065, fontsize=13)
    fig.supylabel('Cumulative percentage of neuron–trial pairs', x=.012, fontsize=12)
    fig.text(.5, .015, 'Response: −0.5 to +3 s · Raw baseline: −2 to −0.5 s · '
             'X-axis linear near zero, logarithmic beyond ±0.5 Hz · No ΔFR cutoff applied', ha='center', fontsize=9)
    fig.savefig(output / f'baseline_delta_distribution_{split}.png', dpi=dpi, facecolor='white')
    plt.close(fig)


def retention_plot(data, output, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    fig.subplots_adjust(top=.77, bottom=.18, left=.08, right=.98, wspace=.12)
    maximum = data.absolute_delta_rate_hz.max() * 1.01
    for ax, split in zip(axes, ('all', 'validation')):
        subset = data[data.spike_count > 5]
        if split == 'validation':
            subset = subset[subset.split == 'validation']
        for condition, color in zip(CONDITIONS, COLORS):
            values = subset.loc[subset.condition == condition, 'absolute_delta_rate_hz'].to_numpy()
            threshold = np.unique(np.r_[0., values, maximum])
            retained = (len(values) - np.searchsorted(np.sort(values), threshold, side='right')) / len(values) * 100
            ax.step(threshold, retained, where='post', color=color, lw=2,
                    label=condition.replace('_', ' · ').title())
        ax.set_title('All trials' if split == 'all' else 'Held-out trials', fontsize=14)
        ax.set_xscale('function', functions=(np.log1p, np.expm1))
        ax.set_xlim(0, maximum)
        ticks = [v for v in (0, .5, 1, 2, 3, 5, 10, 20, 50, 100) if v < maximum]
        ax.set_xticks(ticks, labels=[str(v) for v in ticks], rotation=35)
        ax.set_ylim(0, 101)
        ax.grid(alpha=.16)
        ax.spines[['top', 'right']].set_visible(False)
    axes[1].legend(frameon=False, fontsize=10)
    fig.suptitle('How much do firing rates change on trials with >5 spikes?', fontsize=19, y=.98)
    fig.text(.5, .87, 'Retain pairs with |ΔFR| > threshold · increases and decreases both count', ha='center', fontsize=12)
    fig.supxlabel('Absolute change threshold (Hz; logarithmic spacing)', y=.065, fontsize=12)
    fig.supylabel('Pairs with >5 spikes retained (%)', x=.01, fontsize=12)
    fig.text(.5, .015, 'Changes are differences in mean observed rates, not a test of statistical significance.', ha='center', fontsize=10)
    fig.savefig(output / 'absolute_baseline_delta_retention.png', dpi=dpi, facecolor='white')
    plt.close(fig)


def run(cfg):
    output = Path(cfg.output) / 'neuron_trial_comparison/baseline_change_distributions'
    output.mkdir(exist_ok=True)
    data = observed_changes(cfg)
    columns = ['stored_trial_index', 'unit_id', 'split', 'condition', 'spike_count',
        'baseline_spike_count', 'baseline_rate_hz', 'response_rate_hz', 'delta_rate_hz',
        'absolute_delta_rate_hz', 'model_baseline_rate_hz', 'delta_from_model_baseline_hz']
    data[columns].to_csv(output / 'neuron_trial_baseline_changes.csv', index=False)
    summaries, retentions = [], []
    for split in ('all', 'train', 'validation'):
        subset = data if split == 'all' else data[data.split == split]
        for spike_filter in ('all', 'more_than_5'):
            selected = subset if spike_filter == 'all' else subset[subset.spike_count > 5]
            for condition in ('all', *CONDITIONS):
                group = selected if condition == 'all' else selected[selected.condition == condition]
                summaries.append(dict(split=split, spike_filter=spike_filter, condition=condition,
                    pairs=len(group), median_signed_delta_hz=group.delta_rate_hz.median(),
                    **{f'absolute_delta_p{p}_hz': group.absolute_delta_rate_hz.quantile(p / 100)
                       for p in (25, 50, 75, 90, 95)}))
                for threshold in (.5, 1, 2, 3, 5, 10):
                    keep = group.absolute_delta_rate_hz > threshold
                    retentions.append(dict(split=split, spike_filter=spike_filter, condition=condition,
                        threshold_hz=threshold, retained_pairs=int(keep.sum()), total_pairs=len(group),
                        retained_percent=keep.mean() * 100))
    summary = pd.DataFrame(summaries)
    retention = pd.DataFrame(retentions)
    summary.to_csv(output / 'delta_rate_percentiles.csv', index=False)
    retention.to_csv(output / 'delta_rate_threshold_retention.csv', index=False)
    for split in ('all', 'validation'):
        distributions(data, split, output, cfg.dpi)
    retention_plot(data, output, cfg.dpi)
    print(summary[(summary.condition == 'all') & (summary.spike_filter == 'more_than_5')].to_string(index=False))
    print(retention[(retention.condition == 'all') & (retention.spike_filter == 'more_than_5')
                    & (retention.split == 'validation')].to_string(index=False))
    print(f'Saved baseline-change distributions to {output}')
