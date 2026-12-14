"""Figures for frozen-population readouts and timing-specific controls."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = {
    'existing_decoder': ('Existing decoder', '#9a9a9a'),
    'population_rbf': ('Population: nonlinear', '#d18d49'),
    'population_whitened_linear': ('Population: whitened linear', '#278c87'),
    'population_whitened_rbf': ('Population: whitened nonlinear', '#3876b5'),
    'rate_only_rbf': ('Population rate only', '#b35888'),
    'recording_time_rbf': ('Recording time only', '#bba141'),
    'population_profile_linear': ('Population time profile', '#6f9d55'),
    'local_linear': ('Neuron-local code (control)', '#8b7ba8'),
}


def plot(cfg, output):
    output = Path(output)
    table = pd.read_csv(output / 'unit_readouts.csv')
    table = table[table.observed_mean_hz.ge(cfg.active_rate_hz)]
    summary = pd.read_csv(output / 'readout_summary.csv')
    sessions = list(summary.session.unique())
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    panels = [('rate_r2_median', 'readout_oof', 'A. Trial response magnitude'),
              ('shape_r2_median', 'readout_oof', 'B. Trial temporal shape'),
              ('gain_removed_shape_r2_median', 'readout_oof', 'C. Shape after removing average-profile scaling'),
              ('shape_r2_median', 'fitted', 'D. Temporal shape on readout fitting trials')]
    width = .10
    for ax, (metric, evaluation, title) in zip(axes.flat, panels):
        for i, (method, (label, color)) in enumerate(METHODS.items()):
            rows = summary[(summary.method == method) & (summary.evaluation == evaluation)].set_index('session').loc[sessions]
            ax.bar(np.arange(len(sessions)) + (i - (len(METHODS) - 1) / 2) * width, rows[metric] * 100, width, color=color, label=label)
        ax.axhline(0, c='black', lw=.7)
        ax.set_xticks(range(len(sessions)), sessions, rotation=15)
        ax.set_ylabel('Median per-neuron variance explained (%)')
        ax.set_title(title)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, bbox_to_anchor=(.5, .94), frameon=False, fontsize=9)
    fig.suptitle('What response information can new readouts recover from the frozen population latent?', y=.99)
    fig.subplots_adjust(top=.83, bottom=.14, wspace=.27, hspace=.34)
    fig.text(.06, .035, 'A–C: five outer readout folds; hyperparameters selected using three inner folds. Encoder was already fitted on all trials.\n'
             'D: fit to all recorded trials using regularization selected by readout folds. Existing decoder is centered to remove average-profile error.\n'
             f'Units averaging ≥{cfg.active_rate_hz:g} Hz; 100-ms profiles. Timing/shape variance includes spike noise. Neuron-local code is an information-rich positive control.', fontsize=10)
    fig.savefig(output / 'frozen_readout_recovery.png', dpi=160)
    plt.close(fig)

    null = pd.read_csv(output / 'shuffled_readouts.csv')
    null = null[null.observed_mean_hz.ge(cfg.active_rate_hz)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, evaluation, title in zip(axes, ['fitted', 'readout_oof'], ['Fitted-trial recovery', 'Readout-fold recovery']):
        for i, method in enumerate(['population_whitened_linear', 'population_whitened_rbf']):
            label, color = METHODS[method]
            actual = summary[(summary.method == method) & (summary.evaluation == evaluation)].set_index('session').loc[sessions]
            x = np.arange(len(sessions)) + (i - .5) * .24
            ax.plot(x, actual.shape_r2_median * 100, 'o', color=color, label=label)
            for j, session in enumerate(sessions):
                values = null[(null.recording_id.str[7:17] == session) & (null.method == method) & (null.evaluation == evaluation)]
                selection_name = 'matched_flexibility' if evaluation == 'fitted' else 'retuned'
                values = values[values.null_selection == selection_name]
                values = values.groupby('repeat').shape_r2.median().to_numpy() * 100
                ax.scatter(np.full(len(values), x[j]), values, marker='_', color=color, alpha=.35)
        ax.axhline(0, c='black', lw=.7)
        ax.set_xticks(range(len(sessions)), sessions, rotation=15)
        ax.set_ylabel('Median temporal-shape variance explained (%)')
        ax.set_title(title)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle('True trial alignment versus shuffled trial alignment')
    fig.subplots_adjust(bottom=.22, wspace=.25)
    fig.text(.07, .035, f'Dots: actual alignment. Short marks: {cfg.shuffle_repeats} shuffled target alignments. Left: same hyperparameters as true alignment.\n'
             'Right: nested selection repeated for each shuffle. Whole trial responses are shuffled jointly across neurons; drift is assessed by separate controls.', fontsize=10)
    fig.savefig(output / 'readout_shuffle_controls.png', dpi=160)
    plt.close(fig)

    centroid = pd.read_csv(output / 'centroid_readouts.csv')
    centroid = centroid[centroid.evaluation.eq('readout_oof')]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    methods = [('existing_decoder', 'Existing decoder', '#9a9a9a'),
               ('population_whitened_linear', 'Population latent: whitened linear', '#278c87'),
               ('population_rbf', 'Population latent: nonlinear', '#3876b5'),
               ('rate_time_rbf', 'Count/rate/time: nonlinear', '#b35888'),
               ('local_linear', 'Neuron-local code', '#8b7ba8')]
    for i, (method, label, color) in enumerate(methods):
        medians = centroid[centroid.method.eq(method)].groupby('recording_id').centroid_r2.median()
        values = [medians[medians.index.str[7:17] == session].iloc[0] for session in sessions]
        axes[0].bar(np.arange(len(sessions)) + (i - 2) * .16, np.array(values) * 100, .16, label=label, color=color)
    paired = centroid.pivot(index=['recording_id', 'unit_id'], columns='method', values='centroid_r2')
    comparison = paired.copy()
    comparison['gain_over_control'] = comparison.population_whitened_linear - comparison.rate_time_rbf
    comparison.reset_index().merge(centroid[['recording_id', 'unit_id', 'trials']].drop_duplicates(),
                                   on=['recording_id', 'unit_id']).to_csv(output / 'centroid_comparison.csv', index=False)
    axes[1].scatter(paired.rate_time_rbf * 100, paired.population_whitened_linear * 100, s=15, alpha=.6, c='#3876b5')
    lo = min(-10, np.nanpercentile(paired[['rate_time_rbf', 'population_whitened_linear']], 1) * 100)
    hi = 100
    axes[1].plot([lo, hi], [lo, hi], '--', color='gray')
    outside = ((paired.rate_time_rbf * 100 < lo) | (paired.population_whitened_linear * 100 < lo)).sum()
    axes[1].set_xlim(lo, hi)
    axes[1].set_ylim(lo, hi)
    axes[1].text(.03, .97, f'Zoomed view: {outside} neurons outside axes\nAll scores retained in CSV',
                 transform=axes[1].transAxes, va='top', fontsize=9)
    axes[1].set(xlabel='Nonlinear rate/time controls: centroid R² (%)',
                ylabel='Whitened linear population readout: centroid R² (%)', title='Each point is one eligible neuron')
    axes[0].set_xticks(range(len(sessions)), sessions, rotation=15)
    axes[0].set_ylabel('Median centroid variance explained (%)')
    axes[0].axhline(0, c='black', lw=.7)
    axes[0].legend(fontsize=9, frameon=False)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Timing-specific check: mean spike time within the two-second trial window')
    fig.subplots_adjust(bottom=.22, wspace=.28)
    fig.text(.07, .035, f'Only trials containing ≥{cfg.centroid.min_spikes} spikes; neurons need ≥{cfg.centroid.min_trials} eligible trials. '
             'Centroid does not change when all bin counts are scaled equally.\n'
             'Readouts use nested regularization selection. Folds exclude trials from readout fitting only; the encoder remains frozen.', fontsize=10)
    fig.savefig(output / 'spike_time_centroid_readouts.png', dpi=160)
    plt.close(fig)

    # Explicitly exploratory examples: large improvements and the largest absolute recovery.
    candidates = comparison[comparison.population_whitened_linear > .2]
    selected = list(candidates.sort_values('gain_over_control', ascending=False).head(2).index)
    strongest = comparison.population_whitened_linear.idxmax()
    if strongest not in selected:
        selected.append(strongest)
    if not selected:
        return
    comparison.loc[selected].reset_index().to_csv(output / 'timing_example_selection.csv', index=False)
    predictions = pd.read_csv(output / 'centroid_predictions.csv')
    fig, axes = plt.subplots(2, len(selected), figsize=(5.2 * len(selected), 8), squeeze=False)
    for column, (key, unit) in enumerate(selected):
        example = predictions[predictions.recording_id.eq(key) & predictions.unit_id.eq(unit)]
        actual = example[example.method.eq('population_whitened_linear')].sort_values('trial_row')
        trials = pd.read_csv(Path(cfg.model_run) / 'recordings' / key / 'trials.csv')
        minutes = trials.goCue_start_time.iloc[actual.trial_row.to_numpy()].to_numpy() / 60
        observed = actual.observed_centroid_s.to_numpy() * 1000
        ax = axes[0, column]
        ax.scatter(minutes, observed, s=13, color='#333333', alpha=.6, label='Observed')
        for method, label, color in [('population_whitened_linear', 'Population readout', '#278c87'),
                                      ('rate_time_rbf', 'Nonlinear rate/time control', '#b35888'),
                                      ('existing_decoder', 'Existing decoder', '#bba141')]:
            values = example[example.method.eq(method)].sort_values('trial_row')
            ax.plot(minutes, values.readout_oof_centroid_s.to_numpy() * 1000, lw=1.1, c=color, label=label)
        ax.set(title=f'{key[7:17]} · Unit {unit} · {len(actual)} eligible trials',
               xlabel='Recording time (min)', ylabel='Mean spike time from cue (ms)')
        predicted = actual.readout_oof_centroid_s.to_numpy() * 1000
        ax = axes[1, column]
        ax.scatter(observed, predicted, s=18, color='#278c87', alpha=.65)
        low, high = min(observed.min(), predicted.min()), max(observed.max(), predicted.max())
        ax.plot([low, high], [low, high], '--', c='gray', lw=1)
        values = comparison.loc[(key, unit)]
        ax.text(.04, .96, f'Population: {values.population_whitened_linear:.1%}\nRate/time control: {values.rate_time_rbf:.1%}\nExisting decoder: {values.existing_decoder:.1%}',
                va='top', transform=ax.transAxes, fontsize=11)
        ax.set(xlabel='Observed mean spike time (ms)', ylabel='Readout mean spike time (ms)')
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, bbox_to_anchor=(.5, .95), frameon=False)
    fig.suptitle('Selected neurons with timing information present in the population latent', y=.99)
    fig.subplots_adjust(top=.85, bottom=.18, wspace=.29, hspace=.35)
    fig.text(.055, .035, 'All displayed predictions exclude that trial from readout fitting. Encoder was fitted to all trials; these are exploratory examples.\n'
             'Selection: two largest gains over nonlinear controls among neurons with population R² >20%, plus largest population R².\n'
             'Mean spike time measures where spikes fall within the window; it is not an estimate of exact spike times or a response-onset latency.', fontsize=10)
    fig.savefig(output / 'timing_examples.png', dpi=160)
    plt.close(fig)
