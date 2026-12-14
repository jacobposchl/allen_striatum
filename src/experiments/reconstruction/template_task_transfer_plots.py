"""Task prediction from fixed templates: transferred versus target-trained readouts."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.metrics import confusion_matrix

from src.experiments.reconstruction.response_family_decoding import TARGETS, score
from src.experiments.reconstruction.template_task_transfer import MODELS


def plot(cfg, summary, gains, predictions):
    output = Path(cfg.output)
    displayed = {'source_frequencies': '#aa3377', 'target_frequencies': '#159eae',
                 'target_neurons': '#4477aa', 'context': '#c48a1c'}
    with plt.rc_context({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 1, figsize=(13, 11), gridspec_kw={'height_ratios': [3.3, 1.15]})
        fig.subplots_adjust(left=.30, right=.98, top=.84, bottom=.08, hspace=.36)
        for ax, regression in zip(axes, [False, True]):
            targets = [t for t in TARGETS if t.endswith('_history') == regression]
            for i, target in enumerate(targets):
                chance = 0 if regression else (.25 if target == 'condition' else .5)
                ax.plot([chance, chance], [i - .42, i + .42], color='#cccccc', lw=2)
                for j, (model, color) in enumerate(displayed.items()):
                    row = summary[(summary.target == target) & (summary.model == model)].iloc[0]
                    position = i + (j - 1.5) * .17
                    ax.plot([row.low, row.high], [position, position], color=color, lw=1.5)
                    ax.scatter(row.score, position, color=color, s=30, zorder=3)
            ax.set(yticks=range(len(targets)), yticklabels=[TARGETS[t] for t in targets],
                   ylim=(len(targets) - .5, -.5), xlabel='Held-out R²' if regression else 'Held-out balanced accuracy')
            if not regression:
                ax.set_xlim(0, 1)
            ax.grid(axis='x', color='#eeeeee')
        fig.suptitle('April 9 · Task information in fixed December 10 response templates', fontsize=18, y=.98)
        fig.text(.5, .94, 'Five blocked folds · Fold-local normalization · No neural-model or template adaptation', ha='center', fontsize=12)
        fig.legend(handles=[Line2D([], [], marker='o', color=color, label=MODELS[model]) for model, color in displayed.items()],
                   loc='upper center', bbox_to_anchor=(.5, .92), ncol=2, frameon=False)
        fig.savefig(output / 'fixed_template_task_decoding.png', dpi=cfg.dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        fig, axes = plt.subplots(2, 3, figsize=(14, 10))
        fig.subplots_adjust(left=.08, right=.98, top=.86, bottom=.08, hspace=.60, wspace=.35)
        for row, model in enumerate(['source_frequencies', 'target_frequencies']):
            for column, target in enumerate(['outcome', 'choice', 'condition']):
                ax = axes[row, column]
                subset = predictions[(predictions.model == model) & (predictions.target == target)]
                if target == 'outcome':
                    labels, names = [1, 0], ['Reward', 'Omission']
                elif target == 'choice':
                    labels, names = [0, 1], ['Left', 'Right']
                else:
                    labels, names = [1, 3, 0, 2], ['Left\nreward', 'Right\nreward', 'Left\nomission', 'Right\nomission']
                counts = confusion_matrix(subset.observed, subset.prediction, labels=labels)
                values = counts / counts.sum(1, keepdims=True)
                ax.imshow(values, cmap='Blues', vmin=0, vmax=1)
                for i in range(len(labels)):
                    for j in range(len(labels)):
                        ax.text(j, i, f'{values[i, j]:.0%}\n({counts[i, j]})', ha='center', va='center',
                                color='white' if values[i, j] > .55 else '#172033', fontsize=10)
                title = 'December 10 decoder' if row == 0 else 'April 9 decoder'
                ax.set_title(f'{title}\n{TARGETS[target]} · {score(subset.observed, subset.prediction, False):.1%}', fontsize=11)
                ax.set(xticks=range(len(labels)), xticklabels=names, yticks=range(len(labels)), yticklabels=names,
                       xlabel='Predicted', ylabel='Observed')
        fig.suptitle('Same six family frequencies · Does the task mapping transfer?', fontsize=20, y=.98)
        fig.text(.5, .925, 'Both rows predict April 9 trials · Row percentages; raw counts in parentheses', ha='center', fontsize=12)
        fig.savefig(output / 'transferred_task_confusions.png', dpi=cfg.dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Task decoding with fixed templates</title>
<style>body{font:16px system-ui;max-width:1450px;margin:32px auto;padding:0 24px}p{line-height:1.6}img{width:100%}table{border-collapse:collapse}td,th{padding:6px;border:1px solid #ddd}</style>
<h1>Can the fixed response shapes predict April 9 task variables?</h1>
<p>No neural response model is fitted or run, and R1–R6 remain unchanged. Each observed neuron–trial firing curve is baseline-relative, scaled, and assigned its nearest December 10 template using all 35 bins (−0.5 to +3 seconds; 100 ms). These categorical assignments are used either as six population fractions or as six indicators for every neuron. The labels do not use choice/outcome metadata, smoothing, or other trials’ response curves. This evaluates downstream behavioral information, separately from the preceding hidden-bin reconstruction test.</p>
<p>The transfer decoder is fitted once on December 10’s original training trials, using raw-template family frequencies, then applied to April 9 unchanged. It does not use any April 9 task labels. It uses the same raw-template assignment procedure on both sessions; it does not reuse the earlier decoder trained on neural-model reconstructions.</p>
<p>Five contiguous outer folds cover all April 9 trials. Before assigning templates in each fold, baseline shrinkage priors and per-neuron RMS scales are recalculated solely from that fold’s training trials. Training trial footprints [trial − 5, trial + 1] are disjoint from the full test-block footprint, and overlapping raw baseline/response intervals are also excluded. Current-trial baseline counts are available context. This requires unlabeled April 9 calibration data; it is not calibration-free transfer.</p>
<p>April 9 task readouts are class-balanced linear ridge classifiers or ridge regressions for history fractions. All readouts use a fixed alpha of 100, specified before this run; no test-driven tuning is performed. Feature scaling and imputation fit only on each decoder’s training observations. The April 9 readouts are fitted separately within each fold. Thus supervised task readouts are fitted, but no neuron ID parameters, neural encoder, neural decoder, or templates are adapted.</p>
<p>Targets use the complete behavioral trial tables, including trials missing from neural analysis. A history fraction requires all five preceding task trials to have valid choice/outcome observations. No-choice or unknown trials are not treated as omissions. Future targets are the immediately next actual task trial, and require its cue and outcome to occur after the current response window ends. Source and target readouts never receive future neural features or future task inputs.</p>
<p>Behavior/context controls include time through cubic, bout duration, response latency, programmed left/right reward probability, and target-appropriate task history/current labels. They do not include the target itself. Exact predictor fields are saved. Current outcome/choice decoding is retrospective within a trial, not forecasting before that outcome/choice. Intervals resample original 20-task-trial blocks within each outer fold 1,000 times, conditional on fitted predictions.</p>
<img src="fixed_template_task_decoding.png" alt="Task decoding performance with fixed templates">
<img src="transferred_task_confusions.png" alt="Transferred and within-session task confusions">
<h2>Scores</h2>''' + summary.to_html(index=False, float_format=lambda x:f'{x:.3f}')
    + '<h2>Paired differences</h2>' + gains.to_html(index=False, float_format=lambda x:f'{x:.3f}')
    + '<p><a href="predictions.csv">Every held-out prediction</a> · <a href="fold_audit.csv">Fold audit</a> · <a href="source_decoder_training.csv">Source decoder training</a> · <a href="context_features.csv">Context predictors</a> · <a href="confusion_matrices.csv">All confusion counts</a></p>')
