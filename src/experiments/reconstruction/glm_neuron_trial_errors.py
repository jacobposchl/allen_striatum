"""Matched hidden-bin errors for every neuron and trial, using frozen models."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, SymLogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

from src.experiments.reconstruction.glm_benchmark import prepare
from src.experiments.reconstruction.glm_benchmark_features import (
    behavioral_signals, base_features, masked_population, population_design)


CONDITIONS = ('left_reward', 'right_reward', 'left_omission', 'right_omission')
MODEL_NAMES = {'behavior': 'Behavior GLM', 'population': 'Population GLM'}


def frozen_predictions(data, cfg):
    benchmark = Path(cfg.output)
    selected = pd.read_csv(benchmark / 'selected_models.csv').set_index('mode')
    signals = behavioral_signals(data, cfg)
    features = masked_population(data['counts'], data['baseline'], data['scale'], data['hidden'])
    with np.load(benchmark / 'cache/population_projection.npz') as projection:
        scores = features @ projection['components'].T - projection['mean'] @ projection['components'].T
        scores /= np.sqrt(projection['explained_variance'])
    del features
    predictions = {'reconstruction': data['reconstruction']}
    for mode in MODEL_NAMES:
        spec = selected.loc[mode]
        design, basis = base_features(data, signals, int(spec.basis_count), cfg, mode == 'behavior')
        if mode == 'population':
            design = population_design(design, basis, np.arange(len(data['trials'])), scores,
                                       int(spec.population_dimensions))
        with np.load(benchmark / f'cache/{mode}_coefficients.npz') as fitted:
            keep = fitted['keep']
            design = (design[..., keep] - fitted['design_mean'][keep]) / fitted['design_std'][keep]
            baseline = (np.log1p(data['baseline']) - fitted['baseline_mean']) / fitted['baseline_std']
            log_count = (design.astype(float) @ fitted['weights'] + fitted['intercept']
                         + baseline[:, None].astype(float)
                         * (basis.astype(float) @ fitted['baseline_weights'])[None])
            rate = np.exp(log_count).transpose(0, 2, 1) / .1
        predictions[mode] = (rate - data['baseline'][..., None]) / data['scale'][None, :, None]
    # Preserve the exact trial/bin alignment and recover the earlier benchmark.
    with np.load(benchmark / 'cache/validation_predictions.npz') as saved:
        np.testing.assert_array_equal(data['hidden'][data['held']], saved['mask'])
        np.testing.assert_allclose(data['targets'][data['held']], saved['observed'])
        for mode, prediction in predictions.items():
            np.testing.assert_allclose(prediction[data['held']], saved[mode], rtol=2e-4, atol=2e-4)
    return predictions


def pair_table(data, predictions, benchmark):
    trials, units = data['trials'], data['units']
    n_trials, n_units = len(trials), len(units)
    table = pd.DataFrame({
        'trial_row': np.repeat(np.arange(n_trials), n_units),
        'stored_trial_index': np.repeat(trials.stored_trial_index.to_numpy(), n_units),
        'recording_time_min': np.repeat(trials.onset_s.to_numpy() / 60, n_units),
        'split': np.repeat(trials.split.to_numpy(), n_units),
        'condition': np.repeat(trials.condition.to_numpy(), n_units),
        'unit_id': np.tile(units.id.to_numpy(), n_trials),
        'region': np.tile(units.ccf_acronym.to_numpy(), n_trials),
        'cell_label': np.tile(units.label.to_numpy(), n_trials),
        'spike_count': data['bin_counts'].sum(-1).ravel().astype(int),
        'hidden_bin_count': data['hidden'].sum(-1).ravel(),
    })
    if table.hidden_bin_count.min() < 1:
        raise ValueError('A neuron–trial pair has no hidden bins to score')
    reference = pd.read_csv(benchmark / 'summary.csv')
    for mode, prediction in predictions.items():
        error = (prediction.astype(float) - data['targets'].astype(float)) ** 2
        pair_error = (error * data['hidden']).sum(-1) / data['hidden'].sum(-1)
        if not np.isfinite(pair_error).all():
            raise ValueError(f'Nonfinite {mode} pair errors')
        table[f'{mode}_mse'] = pair_error.ravel()
        table[f'{mode}_mse_hz2'] = (pair_error * data['scale'][None, :] ** 2).ravel()
        held_counts = data['hidden'][data['held']].sum(-1)
        recovered = ((pair_error[data['held']] * held_counts).sum(0) / held_counts.sum(0)).mean()
        expected = reference[(reference.model == mode) & (reference.group == 'all')].normalized_mse.iloc[0]
        np.testing.assert_allclose(recovered, expected, rtol=2e-4)
    assert len(table) == n_trials * n_units
    assert not table.duplicated(['stored_trial_index', 'unit_id']).any()
    assert set(table.condition) == set(CONDITIONS)
    return table


def summarize(table):
    rows = []
    for split in ('all', 'train', 'validation'):
        selected = table if split == 'all' else table[table.split == split]
        for condition in CONDITIONS:
            group = selected[selected.condition == condition]
            for model in MODEL_NAMES:
                x, y = group[f'{model}_mse'], group.reconstruction_mse
                rows.append(dict(split=split, condition=condition, glm=model,
                    neuron_trial_pairs=len(group), trials=group.trial_row.nunique(),
                    mean_glm_mse=x.mean(), mean_reconstruction_mse=y.mean(),
                    median_glm_mse=x.median(), median_reconstruction_mse=y.median(),
                    reconstruction_win_fraction=(y < x).mean(),
                    glm_win_fraction=(x < y).mean(), tie_fraction=(x == y).mean()))
    return pd.DataFrame(rows)


def plot_pairs(table, model, split, output, cfg, limit, norm, minimum_spikes=None,
               absolute_delta_fr=None, color_by_delta_fr=False):
    selected = table if split == 'all' else table[table.split == 'validation']
    if minimum_spikes is not None:
        selected = selected[selected.spike_count >= minimum_spikes]
    if absolute_delta_fr is not None:
        selected = selected[selected.absolute_delta_rate_hz > absolute_delta_fr]
    linear_threshold = .1 if minimum_spikes is not None else .01
    color_column = 'delta_rate_hz' if color_by_delta_fr else 'spike_count'
    colormap = 'RdBu_r' if color_by_delta_fr else 'viridis'
    fig, axes = plt.subplots(2, 2, figsize=(13, 11.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.84, bottom=.11, top=.86, wspace=.14, hspace=.24)
    rng = np.random.default_rng(cfg.seed)
    for ax, condition in zip(axes.flat, CONDITIONS):
        group = selected[selected.condition == condition]
        # Random ordering avoids systematically drawing late trials on top.
        group = group.iloc[rng.permutation(len(group))]
        for fitted, marker, size, alpha in ((True, '.', 8, .32), (False, 'o', 11, .65)):
            points = group[group.split.eq('train') == fitted]
            artist = ax.scatter(points[f'{model}_mse'], points.reconstruction_mse,
                c=points[color_column], cmap=colormap, norm=norm, s=size, marker=marker,
                alpha=alpha, linewidths=0, rasterized=True)
        ax.plot([0, limit], [0, limit], '--', color='#555555', lw=1, zorder=0)
        for axis in ('x', 'y'):
            getattr(ax, f'set_{axis}scale')('symlog', linthresh=linear_threshold, linscale=.6)
            getattr(ax, f'set_{axis}lim')(0 if minimum_spikes is not None else -.0005, limit)
            ticks = [v for v in (0, .01, .1, 1, 10, 100, 1000, 10000)
                     if v < limit and (v == 0 or v >= linear_threshold)]
            getattr(ax, f'set_{axis}ticks')(ticks, labels=[f'{v:g}' for v in ticks])
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.12)
        ax.spines[['top', 'right']].set_visible(False)
        choice, outcome = condition.split('_')
        fraction = (group.reconstruction_mse < group[f'{model}_mse']).mean()
        ax.set_title(f'{choice.title()} · {outcome.title()}\n'
                     f'{len(group):,} pairs · reconstruction lower in {fraction:.1%}', fontsize=12)
    scope = 'All trials (training + held out)' if split == 'all' else 'Held-out trials only'
    if minimum_spikes is not None:
        scope += f' · ≥{minimum_spikes} spikes'
    if absolute_delta_fr is not None:
        scope += f' · |ΔFR| > {absolute_delta_fr:g} Hz'
    fig.suptitle(f'December 10 · {MODEL_NAMES[model]} vs reconstruction\n{scope}', fontsize=19, y=.98)
    subtitle = 'One point = one neuron in one trial · identical hidden bins for both models'
    if absolute_delta_fr is not None or color_by_delta_fr:
        subtitle = 'ΔFR: mean rate (−0.5 to +3 s) − raw baseline rate (−2 to −0.5 s)'
    fig.text(.46, .9, subtitle,
             ha='center', fontsize=11)
    fig.supxlabel(f'{MODEL_NAMES[model]} · normalized MSE', x=.46, y=.058, fontsize=13)
    fig.supylabel('Reconstruction model · normalized MSE', x=.015, fontsize=13)
    cax = fig.add_axes([.88, .29, .018, .4])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=colormap), cax=cax)
    if color_by_delta_fr:
        ticks = [v for v in (-100, -30, -10, -3, -1, 0, 1, 3, 10, 30, 100)
                 if norm.vmin <= v <= norm.vmax]
        label = 'ΔFR from raw baseline (Hz)\nBlue: decrease · red: increase\nColor linear within ±1 Hz; logarithmic beyond'
    else:
        ticks = sorted(set([norm.vmin, norm.vmax] +
            [v for v in (0, 1, 3, 10, 30, 100, 300, 1000, 3000) if norm.vmin <= v <= norm.vmax]))
        label = 'Spikes in the full trial window\n−0.5 to +3 s (logarithmic color spacing)'
    colorbar.set_ticks(ticks, labels=[f'{v:g}' for v in ticks])
    colorbar.set_label(label, fontsize=10)
    fig.text(.86, .25, 'Below diagonal:\nreconstruction better\n\nAbove diagonal:\nGLM better',
             fontsize=11, va='top')
    if split == 'all':
        fig.legend(handles=[Line2D([], [], color='#555555', marker='.', ls='', label='Training'),
                            Line2D([], [], color='#555555', marker='o', ls='', label='Held out')],
                   loc='upper right', bbox_to_anchor=(.99, .86), frameon=False)
    inclusion = 'all qualifying pairs shown' if minimum_spikes is not None else 'no pairs excluded'
    fig.text(.46, .018, f'Axes are logarithmic above {linear_threshold:g} and linear near zero; {inclusion}. '
             'MSE averages hidden 100-ms bins.', ha='center', fontsize=10)
    suffix = '' if minimum_spikes is None else f'_min{minimum_spikes}_spikes'
    if absolute_delta_fr is not None:
        suffix += f'_abs_delta_gt{absolute_delta_fr:g}hz'
    if color_by_delta_fr:
        suffix += '_colored_delta_fr'
    path = output / f'{model}_{split}_neuron_trial_mse{suffix}.png'
    fig.savefig(path, dpi=cfg.dpi, facecolor='white')
    plt.close(fig)
    return path.name


def plot_filtered(cfg, minimum_spikes, absolute_delta_fr=None, color_by_delta_fr=False):
    if minimum_spikes < 0:
        raise ValueError('Minimum spikes must be nonnegative')
    output = Path(cfg.output) / 'neuron_trial_comparison'
    table = pd.read_csv(output / 'neuron_trial_errors.csv')
    if absolute_delta_fr is not None or color_by_delta_fr:
        if absolute_delta_fr is not None and (not np.isfinite(absolute_delta_fr) or absolute_delta_fr < 0):
            raise ValueError('Absolute delta FR threshold must be finite and nonnegative')
        changes = pd.read_csv(output / 'baseline_change_distributions/neuron_trial_baseline_changes.csv')
        table = table.merge(changes[['stored_trial_index', 'unit_id', 'absolute_delta_rate_hz', 'delta_rate_hz']],
                            on=['stored_trial_index', 'unit_id'], how='left', validate='one_to_one')
        if not np.isfinite(table[['absolute_delta_rate_hz', 'delta_rate_hz']]).all().all():
            raise ValueError('Missing baseline change for a neuron–trial pair')
    if absolute_delta_fr is not None:
        table = table[table.absolute_delta_rate_hz > absolute_delta_fr]
    selected = table[(table.split == 'validation') & (table.spike_count >= minimum_spikes)]
    if selected.empty:
        raise ValueError('No held-out pairs meet this spike-count threshold')
    limit = selected[['behavior_mse', 'reconstruction_mse']].max().max() * 1.1
    norm = FuncNorm((np.log1p, np.expm1), vmin=selected.spike_count.min(), vmax=selected.spike_count.max())
    if color_by_delta_fr:
        extent = max(1., float(selected.delta_rate_hz.abs().max()))
        norm = SymLogNorm(linthresh=1., linscale=.6, vmin=-extent, vmax=extent)
    name = plot_pairs(table, 'behavior', 'validation', output, cfg, limit, norm,
                      minimum_spikes, absolute_delta_fr, color_by_delta_fr)
    rows = []
    for condition, group in selected.groupby('condition'):
        rows.append(dict(condition=condition, pairs=len(group), minimum_spikes=minimum_spikes,
            mean_behavior_mse=group.behavior_mse.mean(),
            mean_reconstruction_mse=group.reconstruction_mse.mean(),
            reconstruction_win_percent=100 * (group.reconstruction_mse < group.behavior_mse).mean()))
    summary = pd.DataFrame(rows)
    suffix = ''
    if absolute_delta_fr is not None:
        summary['absolute_delta_fr_strict_threshold_hz'] = absolute_delta_fr
        suffix = f'_abs_delta_gt{absolute_delta_fr:g}hz'
    summary.to_csv(output / f'behavior_validation_min{minimum_spikes}_spikes{suffix}_summary.csv', index=False)
    print(summary.to_string(index=False))
    print(f'{len(selected):,} pairs; saved {output / name}')


def run(cfg):
    torch.set_num_threads(cfg.cpu_threads)
    benchmark = Path(cfg.output)
    output = benchmark / 'neuron_trial_comparison'
    output.mkdir(exist_ok=True)
    data = prepare(cfg)
    print('Applying frozen GLMs to all trials; no fitting or model selection.', flush=True)
    predictions = frozen_predictions(data, cfg)
    table = pair_table(data, predictions, benchmark)
    table.to_csv(output / 'neuron_trial_errors.csv', index=False)
    summary = summarize(table)
    summary.to_csv(output / 'condition_summary.csv', index=False)
    held = table[table.split == 'validation'].copy()
    held['spike_group'] = pd.cut(held.spike_count, [-1, 0, 5, 20, np.inf],
                                labels=['0', '1–5', '6–20', '21+'])
    spike_rows = []
    for group, pairs in held.groupby('spike_group', observed=True):
        for model in MODEL_NAMES:
            spike_rows.append(dict(spike_count_group=group, glm=model, pairs=len(pairs),
                mean_glm_mse=pairs[f'{model}_mse'].mean(),
                mean_reconstruction_mse=pairs.reconstruction_mse.mean(),
                reconstruction_win_fraction=(pairs.reconstruction_mse < pairs[f'{model}_mse']).mean()))
    spike_summary = pd.DataFrame(spike_rows)
    spike_summary.to_csv(output / 'held_out_spike_count_summary.csv', index=False)
    print(summary[summary.split == 'validation'].to_string(index=False), flush=True)
    limit = table[[f'{model}_mse' for model in (*MODEL_NAMES, 'reconstruction')]].max().max() * 1.1
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=table.spike_count.max())
    figures = [(model, split, plot_pairs(table, model, split, output, cfg, limit, norm))
               for split in ('validation', 'all') for model in MODEL_NAMES]
    sections = ''.join(f'<h2>{MODEL_NAMES[model]} — {"held-out trials" if split == "validation" else "all trials"}</h2>'
                       f'<a href="{path}"><img src="{path}"></a>' for model, split, path in figures)
    page = f'''<!doctype html><meta charset="utf-8"><title>December 10 neuron–trial MSE</title>
<style>body{{font:17px system-ui;max-width:1250px;margin:40px auto;padding:0 20px;line-height:1.5}}
img{{width:100%}}table{{border-collapse:collapse;font-size:13px}}td,th{{padding:5px;border:1px solid #ddd}}</style>
<h1>December 10: neuron–trial reconstruction errors</h1>
<p>{len(table):,} neuron–trial pairs: {len(data['units'])} neurons × {len(data['trials'])} trials.
{len(data['held'])} trials ({len(data['held']) * len(data['units']):,} pairs) are held out;
{len(data['train'])} trials were used for fitting. Every pair is included in its condition panel.</p>
<p>Each error averages squared prediction error over that pair’s original hidden 100-ms bins.
Both models use exactly the same target and mask. Rates are baseline-relative and divided by the same
training-derived scale for that neuron; these are the benchmark’s normalized MSE units.
The CSV also contains firing-rate MSE in Hz². Spike colors count all observed spikes in the full
−0.5 to +3 s bout-onset window, including visible and hidden bins.</p>
<p>Below the diagonal favors reconstruction. Axes are linear near zero and logarithmic above 0.01,
with the same limits in every figure. Colors use log(1 + spike count), including zero-spike trials.
All-trial plots mix fitted and held-out predictions; use the held-out plots for model comparison.
These held-out trials previously informed reconstruction checkpoint selection.</p>
<p>The table’s means weight each neuron–trial pair equally. Earlier benchmark means first aggregated
hidden bins within each neuron, so those numerical averages can differ. Reweighting the pair scores
by hidden-bin count reproduces the earlier benchmark.</p>
<p>These plots test trial-specific prediction error. They do not alone isolate variation beyond a
neuron’s condition-average response, and pairs sharing a neuron or trial are not independent samples.</p>
<p><a href="neuron_trial_errors.csv">All pair-level scores (CSV)</a> ·
<a href="condition_summary.csv">Condition summaries (CSV)</a> ·
<a href="held_out_spike_count_summary.csv">Held-out spike-count summaries (CSV)</a></p>
<h2>Held-out condition summaries</h2>{summary[summary.split == 'validation'].to_html(index=False, float_format=lambda x: f'{x:.4f}')}
<h2>Held-out errors by observed spike count</h2>
<p>The reconstruction advantage is concentrated in trials with more spikes. Zero-spike pairs favor
the GLMs. These are descriptive groups based on observed spike count, not separate model fits.</p>
{spike_summary.to_html(index=False, float_format=lambda x: f'{x:.4f}')}
{sections}'''
    (output / 'index.html').write_text(page)
    print(f'Saved {len(table):,} matched neuron–trial pairs and four scatter figures to {output}', flush=True)
