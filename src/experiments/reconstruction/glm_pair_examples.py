"""Contrasting examples selected transparently from the matched held-out comparison."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


CONDITIONS = ('left_reward', 'right_reward', 'left_omission', 'right_omission')
TITLES = {'glm_better': 'Behavior GLM performs much better',
          'reconstruction_better': 'Reconstruction model performs much better',
          'both_good': 'Both models have low error', 'both_bad': 'Both models have high error'}


def select_examples(pairs, trials, units, arrays):
    eligible = pairs[(pairs.split == 'validation') & (pairs.spike_count > 5)].copy()
    eligible['trial_cache_row'] = pd.Index(trials.stored_trial_index).get_indexer(eligible.stored_trial_index)
    eligible['unit_cache_row'] = pd.Index(units.id).get_indexer(eligible.unit_id)
    if (eligible[['trial_cache_row', 'unit_cache_row']] < 0).any().any():
        raise ValueError('A scored pair is missing from the prediction cache')
    t, n = eligible.trial_cache_row.to_numpy(), eligible.unit_cache_row.to_numpy()
    mask = arrays['mask'][t, n]
    eligible['hidden_spikes'] = (arrays['bin_counts'][t, n] * mask).sum(-1)
    for model in ('behavior', 'reconstruction'):
        error = ((arrays[model][t, n].astype(float) - arrays['observed'][t, n]) ** 2 * mask).sum(-1) / mask.sum(-1)
        np.testing.assert_allclose(error, eligible[f'{model}_mse'], rtol=2e-4, atol=2e-5)
    eligible['joint_max_mse'] = eligible[['behavior_mse', 'reconstruction_mse']].max(axis=1)
    eligible['joint_min_mse'] = eligible[['behavior_mse', 'reconstruction_mse']].min(axis=1)
    eligible['glm_advantage'] = eligible.reconstruction_mse - eligible.behavior_mse
    eligible['reconstruction_advantage'] = -eligible.glm_advantage
    examples, used_units = [], set()
    for category in TITLES:
        for condition in CONDITIONS:
            reference = eligible[eligible.condition == condition]
            candidates = reference[(reference.hidden_spikes >= 3) & (reference.hidden_bin_count >= 8)
                                   & ~reference.unit_id.isin(used_units)].copy()
            x, y = candidates.behavior_mse, candidates.reconstruction_mse
            if category == 'glm_better':
                candidates = candidates[(y >= 2 * x) & (x <= reference.behavior_mse.median())]
                candidates = candidates.sort_values('glm_advantage', ascending=False)
            elif category == 'reconstruction_better':
                candidates = candidates[(x >= 2 * y) & (y <= reference.reconstruction_mse.median())]
                candidates = candidates.sort_values('reconstruction_advantage', ascending=False)
            elif category == 'both_good':
                candidates = candidates[candidates.joint_max_mse <= reference.joint_max_mse.quantile(.1)]
                candidates = candidates.sort_values('joint_max_mse')
            else:
                candidates = candidates[(candidates.joint_min_mse >= reference.joint_min_mse.quantile(.9))
                    & (candidates.joint_max_mse <= 2 * candidates.joint_min_mse)]
                candidates = candidates.sort_values('joint_min_mse', ascending=False)
            if candidates.empty:
                raise ValueError(f'No qualifying example for {category}, {condition}')
            row = candidates.iloc[0].to_dict()
            row['example_category'] = category
            row['candidate_count'] = len(candidates)
            row['behavior_error_percentile'] = (reference.behavior_mse <= row['behavior_mse']).mean() * 100
            row['reconstruction_error_percentile'] = (reference.reconstruction_mse <= row['reconstruction_mse']).mean() * 100
            examples.append(row)
            used_units.add(row['unit_id'])
    return pd.DataFrame(examples)


def example_plot(category, selected, trials, units, arrays, output, dpi):
    edges = np.arange(36) * .1 - .5
    centers = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), sharex=True)
    fig.subplots_adjust(left=.07, right=.98, top=.77, bottom=.12, wspace=.18, hspace=.46)
    for ax, condition in zip(axes.flat, CONDITIONS):
        row = selected[selected.condition == condition].iloc[0]
        t, n = int(row.trial_cache_row), int(row.unit_cache_row)
        trial, unit = trials.iloc[t], units.iloc[n]
        observed = arrays['bin_counts'][t, n] / .1
        baseline, scale = arrays['baseline'][t, n], arrays['scale'][n]
        predictions = {model: baseline + arrays[model][t, n] * scale
                       for model in ('behavior', 'reconstruction')}
        hidden = arrays['mask'][t, n]
        for i in np.flatnonzero(hidden):
            ax.axvspan(edges[i], edges[i + 1], color='#d9d9d9', alpha=.65, lw=0, zorder=0)
        ax.stairs(observed, edges, color='#222222', linewidth=1.15, zorder=2)
        ax.scatter(centers[hidden], observed[hidden], color='#222222', s=15, zorder=4)
        ax.plot(centers, predictions['behavior'], color='#0072b2', lw=2, zorder=3)
        ax.plot(centers, predictions['reconstruction'], color='#9b35a5', lw=2, zorder=3)
        ax.axvline(0, color='#159447', ls='--', lw=1)
        if -.5 <= trial.bout_duration_s <= 3:
            ax.axvline(trial.bout_duration_s, color='#d68a18', ls='--', lw=1)
        all_rates = np.r_[observed, *predictions.values()]
        low, high = min(0., all_rates.min()), max(1., all_rates.max())
        ax.set_ylim(low - .05 * (high - low), high + .08 * (high - low))
        ax.set_xlim(-.5, 3)
        ax.set_xticks(np.arange(-.5, 3.01, .5))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(f'{condition.replace("_", " · ").title()} · Unit {int(row.unit_id)} · {unit.ccf_acronym} · {unit.label}\n'
                     f'Trial ID {int(row.stored_trial_index)} · {row.spike_count:g} spikes · {row.hidden_bin_count:g}/35 bins scored\n'
                     f'Normalized MSE: GLM {row.behavior_mse:.3f}  |  Reconstruction {row.reconstruction_mse:.3f}',
                     fontsize=10.5, pad=9)
    fig.suptitle(f'December 10 · {TITLES[category]}', fontsize=20, y=.98)
    fig.text(.5, .925, 'Held-out neuron–trial examples · >5 spikes · no ΔFR filter · original predictions, no refitting',
             ha='center', fontsize=12)
    handles = [Line2D([], [], color='#222222', lw=1.5, marker='o', ms=4, label='Observed (100-ms bins)'),
               Line2D([], [], color='#0072b2', lw=2, label='Behavior GLM'),
               Line2D([], [], color='#9b35a5', lw=2, label='Reconstruction'),
               Patch(facecolor='#d9d9d9', label='Hidden bins: used for MSE'),
               Line2D([], [], color='#159447', ls='--', label='Bout onset'),
               Line2D([], [], color='#d68a18', ls='--', label='Bout offset')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .89), ncol=3, frameon=False, fontsize=10)
    fig.supxlabel('Time from lick-bout onset (s)', y=.06, fontsize=13)
    fig.supylabel('Firing rate (spikes/s)', x=.01, fontsize=13)
    fig.text(.5, .015, 'Y-axis ranges vary across examples. Curves show all bins; only gray bins contribute to MSE. '
             'Observed rates are single-trial counts, not a noise-free firing-rate estimate.', ha='center', fontsize=9)
    name = f'{category}_examples.png'
    fig.savefig(output / name, dpi=dpi, facecolor='white')
    plt.close(fig)
    return name


def run(cfg):
    benchmark = Path(cfg.output)
    output = benchmark / 'neuron_trial_comparison/contrasting_examples'
    output.mkdir(exist_ok=True)
    trials = pd.read_csv(benchmark / 'validation_trials.csv')
    units = pd.read_csv(benchmark / 'units.csv')
    pairs = pd.read_csv(benchmark / 'neuron_trial_comparison/neuron_trial_errors.csv')
    with np.load(benchmark / 'cache/validation_predictions.npz') as saved:
        arrays = {key: saved[key] for key in ('observed', 'mask', 'bin_counts', 'baseline', 'scale', 'behavior', 'reconstruction')}
    selected = select_examples(pairs, trials, units, arrays)
    selected.to_csv(output / 'selected_examples.csv', index=False)
    sections = []
    for category, title in TITLES.items():
        name = example_plot(category, selected[selected.example_category == category], trials, units, arrays, output, cfg.dpi)
        sections.append(f'<h2>{title}</h2><a href="{name}"><img src="{name}"></a>')
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Contrasting neuron–trial examples</title>
<style>body{font:17px system-ui;line-height:1.5;max-width:1400px;margin:30px auto;padding:0 20px}img{width:100%}</style>
<h1>December 10: contrasting held-out neuron–trial examples</h1>
<p>Same behavior GLM, reconstruction model, original hidden bins, and &gt;5-spike subset as the scatter.
No delta-FR filter. Each example additionally has at least three spikes in scored hidden bins
and at least eight hidden bins, to avoid examples scored on a very small fraction of the window.
One example per choice/outcome category, with 16 distinct neurons.</p>
<p><b>Selection:</b> For “much better,” the losing model has at least twice the error and the winner
has error below its condition median; choose the largest absolute error advantage.
For “both low error,” select the smallest maximum of the two errors within the bottom decile.
For “both high error,” select the largest minimum of the two errors within the top decile,
requiring the model errors to be within a factor of two. Neurons already selected are excluded.
These are deliberately selected contrasts, not representative averages.</p>
<p>Curves are converted to firing rate in Hz using the original baseline and scale. Errors remain
normalized MSE, so error values should not be read as Hz². No smoothing or clipping of predictions.
Single-trial counts contain sampling noise; high error does not alone establish a missed reproducible response.
“Both low error” means low compared with other eligible pairs in the same condition, not perfect reconstruction.</p>
<p>Stored trial IDs follow the source table (zero-based, with gaps).
<a href="selected_examples.csv">Selected pairs, scores, and selection details (CSV)</a></p>'''
        + ''.join(sections))
    print(selected[['example_category', 'condition', 'unit_id', 'stored_trial_index', 'spike_count',
                    'hidden_spikes', 'behavior_mse', 'reconstruction_mse']].to_string(index=False))
    print(f'Saved four example figures to {output}')
