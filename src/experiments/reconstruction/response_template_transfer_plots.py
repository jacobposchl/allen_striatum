"""Observed, independently checked curves and fit quality for frozen templates."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.experiments.reconstruction.conditional_group_plots import GROUP_COLORS


def plot(cfg, templates, times, summary, families, metrics):
    output = Path(cfg.output)
    target = pd.read_csv(output / cfg.target_session / 'hidden_response_curves.csv')
    source = pd.read_csv(output / '2024-12-10/hidden_response_curves.csv')
    target_info = metrics[metrics.session == cfg.target_session].iloc[0]
    with plt.rc_context({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
        fig.subplots_adjust(left=.07, right=.98, bottom=.12, top=.80, hspace=.30, wspace=.14)
        for k, ax in enumerate(axes.flat):
            observed = target[target.family == f'R{k + 1}']
            comparison = source[source.family == f'R{k + 1}']
            ax.axhline(0, color='#dddddd', linewidth=.8)
            ax.axvline(0, color='#dddddd', linewidth=.8)
            ax.plot(times, templates[k], color=GROUP_COLORS[k], lw=2.5)
            ax.plot(times, observed.observed, color='#222222', lw=1.8)
            ax.fill_between(times, observed.low, observed.high, color='#555555', alpha=.18, linewidth=0)
            ax.plot(times, comparison.observed, color='#999999', linestyle='--', lw=1.5)
            row = families[(families.session == cfg.target_session) & (families.family == f'R{k + 1}')].iloc[0]
            ax.set_title(f'R{k + 1} · April 9 shape r = {row.hidden_curve_correlation:.2f}', color=GROUP_COLORS[k])
        fig.suptitle('Do the December 10 response templates describe April 9 spikes?', fontsize=20, y=.98)
        fig.text(.5, .93, f'{int(target_info.test_trials)} held-out April 9 trials · {int(target_info.neurons)} neurons · Templates selected from visible bins; curves use hidden bins only', ha='center')
        fig.legend(handles=[Line2D([], [], color='#aa3377', lw=2.5, label='Fixed December 10 template (family color)'),
                            Line2D([], [], color='#222222', lw=1.8, label='April 9 observed hidden bins'),
                            Line2D([], [], color='#999999', linestyle='--', label='December 10 observed hidden bins')],
                   loc='upper center', bbox_to_anchor=(.5, .905), ncol=3, frameon=False)
        fig.supxlabel('Time from lick-bout onset (s)', y=.045)
        fig.supylabel('Baseline-relative firing change / training-derived neuron scale')
        fig.savefig(output / 'observed_template_transfer.png', dpi=cfg.dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(16, 6))
        fig.subplots_adjust(left=.07, right=.98, top=.80, bottom=.24, wspace=.37)
        colors = ['#777777', '#007c91']
        labels = ['December 10', 'April 9']
        baseline_names = ['zero_change', 'training_neuron_mean', 'fixed_neuron_template', 'shuffled_templates']
        baseline_labels = ['Zero firing change', 'Neuron training mean', 'Fixed family per neuron', 'Shuffled template timing']
        for index, (session, name, color) in enumerate(zip(['2024-12-10', cfg.target_session], labels, colors)):
            rows = summary[summary.session == session].set_index('baseline').loc[baseline_names]
            x = np.arange(4) + (index - .5) * .18
            axes[0].vlines(x, rows.low, rows.high, color=color, linewidth=1.5)
            axes[0].scatter(x, rows.improvement_percent, color=color, s=32, label=name)
            family = families[families.session == session]
            axes[1].bar(np.arange(6) + (index - .5) * .36, family.test_assignment_fraction * 100,
                        width=.34, color=color, label=name)
            info = metrics[metrics.session == session].iloc[0]
            values = [info.within_source_distance * 100, info.clear_match_fraction * 100,
                      info.mean_mask_agreement * 100]
            axes[2].bar(np.arange(3) + (index - .5) * .36, values, width=.34, color=color)
        axes[0].axhline(0, color='#aaaaaa', lw=1)
        axes[0].set(title='Prediction of hidden spike bins', ylabel='Error reduction versus baseline (%)',
                    xticks=range(4), xticklabels=baseline_labels)
        axes[0].tick_params(axis='x', labelrotation=35)
        for tick in axes[0].get_xticklabels():
            tick.set_ha('right')
        axes[1].set(title='Closest-template assignments', ylabel='Neuron × trial observations (%)',
                    xticks=range(6), xticklabels=[f'R{k + 1}' for k in range(6)])
        axes[2].set(title='Match distance and uncertainty', ylabel='Percent', ylim=(0, 100),
                    xticks=range(3), xticklabels=['Within source\ndistance range', 'Within range +\n≥10% margin', 'Mean agreement\nacross masks'])
        fig.suptitle('Frozen-template transfer · Fit quality beyond a forced label', fontsize=20, y=.98)
        fig.legend(handles=[Line2D([], [], marker='o', color=color, label=name) for name, color in zip(labels, colors)],
                   loc='upper center', bbox_to_anchor=(.5, .91), ncol=2, frameon=False)
        fig.text(.5, .025, 'Source distance range: family-specific 90th percentile of December 10 training residuals · Labels R1–R6 remain fixed', ha='center')
        fig.savefig(output / 'template_transfer_quality.png', dpi=cfg.dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Fixed response-template transfer</title>
<style>body{font:16px system-ui;max-width:1500px;margin:32px auto;padding:0 24px}p{line-height:1.6}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:6px}</style>
<h1>December 10 response templates applied to April 9 observed spikes</h1>
<p>The six original decoder-derived templates are fixed. No neuron embeddings, shared network weights, response templates, or task decoders are trained. The target is observed bout-aligned firing in 100-ms bins from −0.5 to +3 seconds, baseline-relative to −2 to −0.5 seconds, divided by a fixed per-neuron training RMS scale with a 1 Hz floor. Baseline shrinkage priors and scales use April 9 calibration trials only. Each test trial’s baseline counts are observed context.</p>
<p>April 9 reserves approximately 20% of eligible trials in contiguous blocks distributed over ten recording-time segments, balancing the four conditions. Overlapping baseline/response windows are purged from calibration. December 10 uses the original 79 validation trials and its original training normalization. It is a source reference, not an independent new-session test.</p>
<p>At each of ten random mask repetitions, 35% of response bins are hidden in 200-ms blocks. Every neuron–trial curve selects its nearest fixed template using visible bins only, with no gain, offset, or timing adjustment. Hidden-bin squared error is averaged equally across neurons and trials. Observed family curves use only hidden bins, aggregated over mask repetitions; the same observed bin can contribute in multiple repeats. Correlations describe the aggregated hidden curves, not single-trial reconstruction accuracy.</p>
<p>Baselines are zero firing change, the neuron’s training mean curve, and its single fixed template selected from that training mean. Twenty temporal-null dictionaries share a random permutation of the 35 bins across all six templates, preserving family amplitudes and inter-template distances while disrupting alignment. Each null independently selects templates from visible bins, and its hidden errors are averaged—not its predictions. Positive error reduction means matched templates outperform that baseline. Intervals resample the ten recording-time segments 1,000 times, preserving all neurons within a trial.</p>
<p>Separate full-window assignments are descriptive and not held-out prediction evidence. A far match exceeds the assigned family’s 90th-percentile residual RMSE on December 10 training raw curves. A clear match additionally has at least a 10% relative squared-distance gap between the best and second-best templates. These are explicit diagnostics, not posterior probabilities or proof of six discrete classes. Mask agreement is the largest family frequency among ten masked assignments for each neuron–trial curve. A dominant default family can make agreement high, so occupancy is shown alongside it.</p>
<p>Condition labels are used for split balancing only, never template matching. No firing-rate smoothing, trial averaging, family refitting, or target-session task decoding is used. Spike-bin prediction controls test whether assigning families has predictive value beyond simply forcing all observations into six labels. This experiment tests the fixed response repertoire; it does not yet establish transfer of a behavioral decoder.</p>
<img src="observed_template_transfer.png" alt="Observed responses versus transferred templates">
<img src="template_transfer_quality.png" alt="Template transfer fit and uncertainty">
<h2>Hidden-bin prediction</h2>''' + summary.to_html(index=False, float_format=lambda x:f'{x:.4f}')
    + '<h2>Matching quality</h2>' + metrics.to_html(index=False, float_format=lambda x:f'{x:.3f}')
    + '<h2>Family-level fits</h2>' + families.to_html(index=False, float_format=lambda x:f'{x:.3f}')
    + '<p><a href="prediction_scores.csv">Prediction comparisons</a> · <a href="matching_quality.csv">Matching diagnostics</a> · <a href="family_fit_summary.csv">Family fits</a></p>')
