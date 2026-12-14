"""Matched held-out response plots and full-model variation compression diagnostics."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
FULL_COLOR, TEMPLATE_COLOR = '#226ab1', '#e07a16'


def population_plot(summary, units, scores, cfg):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    labels = [('across_trials', 'All trial-to-trial changes', FULL_COLOR),
              ('within_condition', 'Changes within choice/outcome', '#8a479d'),
              ('shape_only', 'Shape changes, trial mean removed', '#328b6c')]
    for name, label, color in labels:
        frame = summary[summary.comparison.eq(name)].sort_values('k')
        axes[0, 0].plot(frame.k, 100 * frame.retained_variation, 'o-', label=label, color=color)
        axes[0, 1].plot(frame.k, 100 * frame.template_variance_ratio, 'o-', color=color)
    axes[0, 0].axhline(0, color='gray', lw=.7)
    axes[0, 0].axhline(100, color='gray', lw=.7, ls=':')
    axes[0, 0].set(title='How well are the full model’s changes preserved?',
                   ylabel='Centered variation explained (%)', xlabel='Number of clusters (K)')
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[0, 1].axhline(100, color='gray', lw=.7, ls=':')
    axes[0, 1].set(title='How much do template responses vary?',
                   ylabel='Template variance / full-model variance (%)', xlabel='Number of clusters (K)')
    frame = summary[summary.comparison.eq('across_trials')].sort_values('k')
    axes[1, 0].bar(frame.k, frame.centered_mismatch, label='Mismatch in trial-to-trial changes', color=FULL_COLOR)
    axes[1, 0].bar(frame.k, frame.mean_curve_error, bottom=frame.centered_mismatch,
                  label='Mismatch in each neuron’s mean curve', color='#b9c1cb')
    axes[1, 0].set(title='Where is response detail lost?', xlabel='Number of clusters (K)',
                   ylabel='Template versus full-model MSE')
    axes[1, 0].legend(frameon=False, fontsize=9)
    full = scores[scores.method.eq('continuous_model')].set_index('unit_id')
    retained = units[units.k.eq(cfg.example_k) & units.comparison.eq('across_trials')].set_index('unit_id')
    retained = retained.loc[full.index]
    ordinary = 100 * retained.loc[~full.infrequent_response, 'retained_variation']
    rare = 100 * retained.loc[full.infrequent_response, 'retained_variation']
    lower = np.floor(100 * retained.retained_variation.min() / 10) * 10
    upper = np.ceil(100 * retained.retained_variation.max() / 10) * 10
    axes[1, 1].hist([ordinary, rare], bins=np.linspace(lower, upper, 31), stacked=True,
                    color=['#b9c1cb', '#8a479d'], label=['Other neurons', 'Infrequent-response neurons'])
    median = 100 * retained.retained_variation.median()
    axes[1, 1].axvline(0, color='gray', lw=.7)
    axes[1, 1].axvline(median, color='black', ls='--', lw=1.5, label=f'Median neuron: {median:.1f}%')
    axes[1, 1].set(title=f'How much is preserved for individual neurons? · K={cfg.example_k}',
                   xlabel='Centered full-model variation explained (%)', ylabel='Number of neurons')
    axes[1, 1].legend(frameon=False, fontsize=9)
    for ax in axes.ravel():
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · What changes when responses become cluster templates?', fontsize=16)
    fig.text(.5, .02, '79 held-out trials · 318 neurons · Variation metrics compare templates with full-model predictions.\n'
             'Centering removes each method’s mean curve per neuron; within-condition centering also removes choice/outcome means.\n'
             'These are model-variation diagnostics, not estimates of the fraction of biological variability captured.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .11, 1, .95))
    fig.savefig(Path(cfg.output) / 'variation_loss_summary.png', dpi=cfg.plot_dpi)
    plt.close(fig)


def unit_figures(data, full, compressed, trials, neuron, metrics, scores, cfg):
    unit = data['units'].iloc[neuron]
    observed = data['target'][:, neuron]
    predictions = [observed, full[:, neuron], compressed[:, neuron]]
    names = ['Observed spikes', 'Full model', f'K={cfg.example_k} template']
    rate_label = 'Baseline-relative firing / fixed neuron scale'
    label = f'December 10 · Unit {int(unit.id)} · {unit.ccf_acronym} · {unit.label}'
    value = metrics.set_index('unit_id').loc[unit.id].retained_variation
    score = scores[scores.unit_id.eq(unit.id)].set_index('method')
    detail = (f'Full-model changes preserved: {value:.1%} · Hidden-bin trial R²: full model '
              f'{score.loc["continuous_model", "trial_variation_r2"]:.3f}, templates '
              f'{score.loc[f"k{cfg.example_k}", "trial_variation_r2"]:.3f}')
    limit = max(.1, np.percentile(np.abs(observed), cfg.heatmap_percentile))
    fig, axes = plt.subplots(4, 3, figsize=(13, 12), sharex=True)
    for row, condition in enumerate(CONDITIONS):
        rows = np.flatnonzero(trials.condition.eq(condition))
        for col, (values, name) in enumerate(zip(predictions, names)):
            ax = axes[row, col]
            matrix = ax.imshow(values[rows], aspect='auto', interpolation='nearest', cmap='RdBu_r',
                vmin=-limit, vmax=limit, extent=(-.5, 3, len(rows)-.5, -.5))
            ax.axvline(0, color='#29b52b', lw=1.5)
            ax.plot(trials.bout_duration_s.iloc[rows], np.arange(len(rows)), color='#963da1', lw=1.5)
            ax.set_xlim(-.5, 3)
            ticks = np.unique(np.linspace(0, len(rows)-1, 3).round().astype(int))
            ax.set_yticks(ticks, trials.stored_trial_index.iloc[rows[ticks]].astype(int))
            if col == 0:
                ax.set_ylabel(condition.replace('_', ' · ').title(), fontsize=11)
            if row == 0:
                ax.set_title(name)
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(label, fontsize=17, y=.985)
    fig.text(.5, .953, detail, ha='center', fontsize=10)
    fig.legend(handles=[Line2D([], [], color='#29b52b', label='Bout onset'),
                        Line2D([], [], color='#963da1', label='Measured bout offset')],
               loc='upper center', bbox_to_anchor=(.5, .94), ncol=2, frameon=False)
    fig.supxlabel('Time from lick-bout onset (s)', y=.06)
    fig.supylabel('Held-out trial · original stored trial ID (first → last)', x=.01)
    fig.subplots_adjust(left=.1, right=.89, top=.89, bottom=.11, hspace=.27, wspace=.18)
    color_ax = fig.add_axes([.92, .26, .017, .47])
    fig.colorbar(matrix, cax=color_ax, extend='both', label=rate_label)
    fig.text(.5, .02, f'100 ms bins · No temporal or trial averaging · Identical rows and color limits across columns\n'
             f'Color limits: {cfg.heatmap_percentile}th percentile of observed magnitude. All raw bins shown; only hidden bins are scored.',
             ha='center', fontsize=10)
    fig.savefig(Path(cfg.output) / f'unit_{int(unit.id)}_heatmaps.png', dpi=cfg.plot_dpi)
    plt.close(fig)

    fig, axes = plt.subplots(4, 3, figsize=(14, 11), sharex=True, sharey=True)
    times = np.arange(observed.shape[-1]) * .1 - .45
    for row, condition in enumerate(CONDITIONS):
        rows = np.flatnonzero(trials.condition.eq(condition))
        selected = rows[np.linspace(0, len(rows)-1, 3).round().astype(int)]
        for col, trial_index in enumerate(selected):
            ax = axes[row, col]
            hidden = data['hidden'][trial_index, neuron]
            for bin_index in np.flatnonzero(hidden):
                ax.axvspan(times[bin_index]-.05, times[bin_index]+.05, facecolor='#dddddd', alpha=.65, zorder=0)
            ax.step(times, observed[trial_index], where='mid', color='#333333', lw=1, label='Observed spikes')
            ax.plot(times, full[trial_index, neuron], color=FULL_COLOR, lw=2, label='Full model')
            ax.plot(times, compressed[trial_index, neuron], color=TEMPLATE_COLOR, lw=2, ls='--', label=f'K={cfg.example_k} template')
            ax.axvline(0, color='#29b52b', lw=1)
            ax.axvline(trials.bout_duration_s.iloc[trial_index], color='#963da1', lw=1)
            trial = trials.iloc[trial_index]
            ax.set_title(f'Trial {int(trial.stored_trial_index)} · {trial.onset_s/60:.1f} min', fontsize=10)
            if col == 0:
                ax.set_ylabel(condition.replace('_', ' · ').title())
            ax.set(xlim=(-.5, 3), xticks=[0, 1, 2, 3])
            ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .935), ncol=3, frameon=False)
    fig.suptitle(label + ' · Matched single-trial curves', fontsize=16, y=.99)
    fig.text(.5, .958, detail, ha='center', fontsize=10)
    fig.supylabel(rate_label, x=.008)
    fig.supxlabel('Time from lick-bout onset (s)', y=.065)
    fig.text(.5, .02, 'Earliest, middle, and latest held-out trial within each condition · 100 ms bins · No averaging\n'
             'Gray bands: hidden bins used for scoring · Green: bout onset · Purple: measured bout offset · Curves are not clipped',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(.02, .1, 1, .9))
    fig.savefig(Path(cfg.output) / f'unit_{int(unit.id)}_curves.png', dpi=cfg.plot_dpi)
    plt.close(fig)


def gallery(summary, chosen, retained_benefit, cfg):
    output = Path(cfg.output)
    relevant = summary[summary.k.eq(cfg.example_k)].set_index('comparison')
    contents = []
    for row in chosen.itertuples():
        contents.append(f'<h2>Unit {row.unit_id}</h2><p>{row.selection}. Centered full-model variation explained: '
            f'{row.retained_variation:.1%}. Templates occupied: {row.occupied_templates}; most frequent template: '
            f'{row.modal_template_fraction:.1%} of held-out trials.</p><img src="unit_{row.unit_id}_heatmaps.png" alt="Matched response heatmaps">'
            f'<img src="unit_{row.unit_id}_curves.png" alt="Matched single-trial response curves">')
    html = f'''<!doctype html><meta charset="utf-8"><title>Trial variation lost to response templates</title>
<style>body{{font:16px system-ui;max-width:1500px;margin:30px auto;padding:0 24px;line-height:1.5}}img{{width:100%;margin:15px 0}}
th,td{{padding:7px 12px;border-bottom:1px solid #ddd}}table{{border-collapse:collapse}}</style>
<h1>December 10: raw responses, full model, and K={cfg.example_k} templates</h1>
<p>All figures use the same 79 held-out trials and frozen epoch-99 repulsion model. The previous training-only
KMeans centroids and training-derived response templates are unchanged.</p>
<p>After subtracting each method's own mean response curve per neuron, K={cfg.example_k} preserves
{relevant.loc['across_trials', 'retained_variation']:.1%} of the full model's trial-to-trial changes, as measured by
1 − centered squared mismatch / full-model centered variance. Within choice/outcome conditions, it preserves
{relevant.loc['within_condition', 'retained_variation']:.1%}. Removing each trial's mean rate gives
{relevant.loc['shape_only', 'retained_variation']:.1%} for changes in temporal shape.</p>
<p>Population percentages pool normalized squared errors and variances (so neurons with more model variation
contribute more). The median neuron's retention is {relevant.loc['across_trials', 'median_neuron_retention']:.1%}.
These are descriptive comparisons to the full model, not fractions of biological variance explained.
The separate raw-spike test retains {retained_benefit:.1%} of the full model's improvement over each neuron's
training-mean response. A negative number means the templates perform worse than that reference.</p>
<img src="variation_loss_summary.png" alt="Population variation loss">
<h2>How to read these figures</h2>
<p>Observed responses are actual 100 ms spike counts converted to firing rate, with the same baseline subtraction
and fixed training-derived neuron scale as the model. There is no smoothing, log transform, or per-trial z-scoring.
Heatmap rows match across the three columns and increase chronologically within each condition. Stored trial IDs
are shown directly (they are zero-based and can have gaps). Color limits are shared within each neuron and may clip
extreme values; single-trial curves show the complete values. Measured bout offsets beyond +3 s fall outside the plot.</p>
<p>Curves show the earliest, middle, and latest held-out trial in each choice/outcome condition, chosen without
looking at reconstruction quality. Gray curve-panel bands mark hidden scored bins; other raw bins are shown for
context. The full model receives partially visible population activity, not the scored hidden bins.</p>
<p>The four familiar neurons are followed by three examples near the 10th, 50th, and 90th percentiles of variation
retention among neurons in the upper half of model variance. These examples illustrate the range; population metrics
include all 318 neurons. Mean centering is used only for diagnostics, never to fit or correct template predictions.</p>
<p><a href="variation_summary.csv">Variation summary</a> · <a href="neuron_variation.csv">Per-neuron variation</a> ·
<a href="prediction_loss.csv">Raw-spike prediction loss</a> · <a href="example_selection.csv">Example selection</a> ·
<a href="curve_example_trials.csv">Plotted trial IDs</a></p>{''.join(contents)}'''
    (output / 'index.html').write_text(html)
    parent = Path(cfg.prediction_source) / 'index.html'
    relative = output.relative_to(Path(cfg.prediction_source)) / 'index.html'
    if parent.exists() and str(relative) not in parent.read_text():
        parent.write_text(parent.read_text() + f'<p><a href="{relative}">Trial-variation loss: raw, full-model, and template responses</a></p>')
