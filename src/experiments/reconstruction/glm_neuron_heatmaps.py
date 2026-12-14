"""Full-session five-trial response views, with independent unsmoothed scores."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch

from src.experiments.reconstruction.glm_benchmark import prepare
from src.experiments.reconstruction.glm_neuron_trial_errors import frozen_predictions
from src.experiments.reconstruction.neuron_response_gallery import centered_trial_mean, CONDITIONS


TITLES = {'glm_better': 'GLM lower error', 'reconstruction_better': 'Reconstruction lower error',
          'both_good': 'Both models: low error', 'both_bad': 'Both models: high error'}


def select_neurons(pairs):
    held = pairs[(pairs.split == 'validation') & (pairs.spike_count > 5)]
    scores = held.groupby('unit_id').agg(pairs=('behavior_mse', 'size'),
        glm=('behavior_mse', 'mean'), reconstruction=('reconstruction_mse', 'mean'),
        conditions=('condition', 'nunique'))
    scores['eligible'] = (scores.pairs >= 20) & (scores.conditions == 4)
    scores['glm_improvement'] = 1 - scores.glm / scores.reconstruction
    scores['reconstruction_improvement'] = 1 - scores.reconstruction / scores.glm
    scores['joint_max'] = scores[['glm', 'reconstruction']].max(axis=1)
    scores['joint_min'] = scores[['glm', 'reconstruction']].min(axis=1)
    eligible = scores[scores.eligible].copy()
    rows = []
    for category, column, ascending in [('glm_better', 'glm_improvement', False),
                                      ('reconstruction_better', 'reconstruction_improvement', False),
                                      ('both_good', 'joint_max', True), ('both_bad', 'joint_min', False)]:
        row = eligible.sort_values(column, ascending=ascending).iloc[0].copy()
        row['unit_id'], row['category'] = row.name, category
        rows.append(row)
        eligible = eligible.drop(row.name)
    return scores.reset_index(), pd.DataFrame(rows).reset_index(drop=True)


def plot_neuron(data, predictions, pairs, selection, output, dpi, correlations=None):
    trials, units = data['trials'], data['units']
    unit_id = int(selection.unit_id)
    n = int(np.flatnonzero(units.id.to_numpy() == unit_id)[0])
    unit = units.iloc[n]
    counts = data['bin_counts'][:, n].astype(float)
    values = {'observed': counts}
    negative_fraction = {}
    for model in ('behavior', 'reconstruction'):
        expected = (predictions[model][:, n].astype(float) * data['scale'][n]
                    + data['baseline'][:, n, None]) * .1
        negative_fraction[model] = float((expected < 0).mean())
        # Match the reference gallery: rectify only for count-color display.
        values[model] = np.maximum(expected, 0)
    panels, averaged = [], {name: np.empty_like(counts) for name in values}
    for condition, label in CONDITIONS:
        rows = np.flatnonzero(trials.condition.eq(condition))
        panels.append((condition, label, rows))
        for model, matrix in values.items():
            averaged[model][rows] = centered_trial_mean(matrix[rows], 5)
    limit = max(.1, max(matrix.max() for matrix in averaged.values()))
    cmap = LinearSegmentedColormap.from_list('white_red',
        ['#ffffff', '#fee0d2', '#fc9272', '#de2d26', '#a50f15'])
    fig = plt.figure(figsize=(21, 5.5 if correlations is not None else 11))
    outer = fig.add_gridspec(2, 2, left=.06, right=.925,
                           bottom=.19 if correlations is not None else .10,
                           top=.825 if correlations is not None else .80,
                           wspace=.07 if correlations is not None else .15,
                           hspace=.85 if correlations is not None else .32)
    panel_scores = []
    for (r, c), (condition, label, rows) in zip([(0, 0), (0, 1), (1, 0), (1, 1)], panels):
        inner = outer[r, c].subgridspec(1, 3, wspace=.06 if correlations is not None else .10)
        axes = []
        errors = {model: float(np.mean((averaged[model][rows] - averaged['observed'][rows]) ** 2))
                  for model in ('behavior', 'reconstruction')}
        for j, (model, title) in enumerate([('observed', 'Observed'), ('behavior', 'GLM'),
                                           ('reconstruction', 'Reconstruction')]):
            ax = fig.add_subplot(inner[0, j], sharey=axes[0] if axes else None)
            axes.append(ax)
            im = ax.imshow(np.log1p(averaged[model][rows]), cmap=cmap, vmin=0, vmax=np.log1p(limit),
                aspect='auto', interpolation='nearest', extent=(-.5, 3., len(rows) + .5, .5))
            ax.axvline(0, color='#368e41', lw=.9, alpha=.85)
            ax.set(xlim=(-.5, 3), ylim=(len(rows) + .5, .5), xticks=[-.5, 0, 1, 2, 3],
                   yticks=np.unique(np.r_[1, np.arange(50, len(rows), 50), len(rows)]))
            ax.set_title('Raw' if correlations is not None and model == 'observed' else title,
                         fontsize=22 if correlations is not None else 11, fontweight='normal')
            ax.tick_params(axis='both', labelsize=9)
            if correlations is not None:
                # Keep endpoint labels inside each panel when columns are close.
                ax.set_xticks([-.5, 0, 1, 2, 3], labels=['−0.5', '0', '1', '2', '3'])
                ax.get_xticklabels()[0].set_ha('left')
                ax.get_xticklabels()[-1].set_ha('right')
            ax.spines[['top', 'right']].set_visible(False)
            if j == 0:
                held_ranks = np.flatnonzero(trials.iloc[rows].split.eq('validation')) + 1
                ax.plot(np.full(len(held_ranks), -.03), held_ranks, linestyle='none', marker='_',
                    markersize=4, markeredgewidth=1, color='#2877bc', transform=ax.get_yaxis_transform(), clip_on=False)
            else:
                ax.tick_params(axis='y', left=False, labelleft=False)
        bounds = outer[r, c].get_position(fig)
        panel_title = f'{label} · averaged-view MSE: GLM {errors["behavior"]:.3g} / Recon {errors["reconstruction"]:.3g}'
        if correlations is not None:
            panel_title = label
        fig.text((bounds.x0 + bounds.x1) / 2,
                 bounds.y1 + (.09 if correlations is not None else .046), panel_title,
                 ha='center', fontsize=24 if correlations is not None else 12,
                 fontweight='bold' if correlations is not None else 'normal')
        scored = pairs[(pairs.unit_id == unit_id) & (pairs.split == 'validation')
                       & (pairs.spike_count > 5) & (pairs.condition == condition)]
        panel_scores.append(dict(unit_id=unit_id, category=selection.category, condition=condition,
            scored_pairs=len(scored), glm_heldout_normalized_mse=scored.behavior_mse.mean(),
            reconstruction_heldout_normalized_mse=scored.reconstruction_mse.mean(),
            glm_averaged_view_count_mse=errors['behavior'],
            reconstruction_averaged_view_count_mse=errors['reconstruction'],
            reconstruction_negative_prediction_fraction=negative_fraction['reconstruction']))
    if correlations is None:
        fig.suptitle(f'December 10 · Unit {unit_id} · {unit.ccf_acronym} · {unit.label}', fontsize=20, y=.985)
        fig.text(.49, .95, f'{TITLES[selection.category]} · 100 ms bins · centered 5-trial mean · log(1 + count) colors',
                 ha='center', fontsize=13)
        metric_text = f'Held-out normalized MSE: GLM {selection.glm:.3f} / Reconstruction {selection.reconstruction:.3f}' \
                     f' · {int(selection.pairs)} pairs with >5 spikes · no ΔFR filter'
        fig.text(.49, .919, metric_text, ha='center', fontsize=12)
    if correlations is None:
        fig.legend(handles=[Line2D([], [], color='#368e41', lw=1, label='Lick-bout onset'),
                            Line2D([], [], color='#2877bc', marker='_', ls='', label='Held-out center trial')],
                   loc='upper center', bbox_to_anchor=(.49, .89),
                   ncol=2, frameon=False, fontsize=10)
    fig.supxlabel('Time from lick-bout onset (s)', x=.49, y=.025 if correlations is not None else .045,
                  fontsize=28 if correlations is not None else 14)
    fig.supylabel('Trials chronological' if correlations is not None else 'Trial within condition (first → last)',
                  x=.012, fontsize=28 if correlations is not None else 14)
    cax = fig.add_axes([.945, .27, .01, .42])
    ticks = MaxNLocator(nbins=5, min_n_ticks=3).tick_values(0, limit)
    ticks = ticks[(ticks >= 0) & (ticks <= limit)]
    bar = fig.colorbar(im, cax=cax, ticks=np.log1p(ticks))
    bar.ax.set_yticklabels([f'{tick:g}' for tick in ticks])
    bar.set_label('Average 100 millisecond bin spikes (log)' if correlations is not None
                  else 'Mean spikes per 100 ms bin · log(1 + count)', fontsize=11)
    if correlations is None:
        fig.text(.49, .012, 'Shared scale within neuron. Display includes all trials and averages may mix train/held-out trials. '
                 'Ranking uses unsmoothed hidden bins. Negative predictions clipped only for display.', ha='center', fontsize=9, color='#555555')
    filename = f'{selection.category}_unit_{unit_id}.png'
    fig.savefig(output / filename, dpi=dpi, facecolor='white')
    plt.close(fig)
    return filename, panel_scores


def run(cfg):
    torch.set_num_threads(cfg.cpu_threads)
    output = Path(cfg.output) / 'neuron_trial_comparison/neuron_heatmap_examples'
    output.mkdir(exist_ok=True)
    pairs = pd.read_csv(Path(cfg.output) / 'neuron_trial_comparison/neuron_trial_errors.csv')
    scores, selected = select_neurons(pairs)
    scores.to_csv(output / 'neuron_ranking.csv', index=False)
    selected.to_csv(output / 'selected_neurons.csv', index=False)
    data = prepare(cfg)
    predictions = frozen_predictions(data, cfg)
    sections, panel_scores = [], []
    for row in selected.itertuples(index=False):
        name, rows = plot_neuron(data, predictions, pairs, row, output, cfg.dpi)
        sections.append(f'<h2>{TITLES[row.category]}: unit {int(row.unit_id)}</h2><a href="{name}"><img src="{name}"></a>')
        panel_scores.extend(rows)
    pd.DataFrame(panel_scores).to_csv(output / 'panel_scores.csv', index=False)
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Neuron heatmap examples</title>
<style>body{font:17px system-ui;line-height:1.5;max-width:1700px;margin:30px auto;padding:0 20px}img{width:100%}</style>
<h1>December 10: observed, GLM, and reconstruction response heatmaps</h1>
<p>Each figure shows one neuron across all trials in four choice/outcome panels, with observed counts,
behavior-GLM expected counts, and reconstruction expected counts side by side. The layout and preprocessing
match the reference neuron gallery: native 100-ms bins, centered five-trial means within each condition,
then log(1 + count) colors. Boundary windows use fewer trials. One shared scale per neuron.</p>
<p>Rows include all training and held-out trials, even pairs with five or fewer spikes. Blue ticks mark held-out
center trials; their displayed averages may include training neighbors. Negative implied reconstruction counts
are clipped to zero before display averaging, as in the reference; no clipping changes the validation scores.</p>
<p><b>Neuron selection:</b> average normalized MSE across held-out pairs with more than five spikes and no delta-FR
filter. Require at least 20 such trials and representation of all four conditions. Select largest fractional
GLM improvement, largest fractional reconstruction improvement, smallest maximum of both errors, and largest
minimum of both errors, using different neurons. Across-neuron rankings use unsmoothed original hidden bins;
neuron-level advantages are less extreme than the earlier single-trial examples.</p>
<p>Panel titles report averaged-view count MSE for the full displayed images, before log colors.
Those descriptive values include training trials and differ from the normalized held-out scores at the top.
The selected examples illustrate contrasts and are not unbiased population summaries.</p>
<p><a href="selected_neurons.csv">Selected neurons</a> · <a href="neuron_ranking.csv">Neuron rankings</a> ·
<a href="panel_scores.csv">Panel scores</a></p>''' + ''.join(sections))
    print(selected[['category', 'unit_id', 'pairs', 'glm', 'reconstruction']].to_string(index=False))
    print(f'Saved heatmap examples to {output}')
