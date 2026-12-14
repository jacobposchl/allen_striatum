"""Stability versus prediction plots for frozen joint-space response templates."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLUSTER_COLOR = '#3855a5'
BASELINES = [('training_neuron_mean', 'Neuron training mean', '#777777', '--'),
             ('continuous_model', 'Full continuous model', '#119486', ':')]


def metric_panel(ax, summary, clusters, metric, title, ylabel, bands=True):
    x = clusters.k.to_numpy()
    ax.plot(x, clusters[metric], 'o-', color=CLUSTER_COLOR, label='Cluster templates')
    if bands:
        ax.fill_between(x, clusters[f'{metric}_p025'], clusters[f'{metric}_p975'],
                        color=CLUSTER_COLOR, alpha=.13)
    for method, label, color, style in BASELINES:
        ax.axhline(summary.loc[method, metric], color=color, ls=style, lw=1.7, label=label)
    ax.set(title=title, xlabel='Number of clusters (K)', ylabel=ylabel, xticks=x)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.15)


def report(cfg):
    output = Path(cfg.output)
    summary = pd.read_csv(output / 'summary.csv').set_index('method')
    clusters = summary[summary.k.gt(0)].sort_values('k')
    paired = pd.read_csv(output / 'paired_comparisons.csv')
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13, 'figure.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    x = clusters.k.to_numpy()
    axes[0].plot(x, clusters.adjusted_rand_mean, 'o-', color=CLUSTER_COLOR)
    axes[0].fill_between(x, clusters.adjusted_rand_p025, clusters.adjusted_rand_p975,
                         color=CLUSTER_COLOR, alpha=.13)
    axes[0].set(title='Clustering stability', xlabel='Number of clusters (K)',
                ylabel='Adjusted Rand index · higher is better', xticks=x, ylim=(0, 1.025))
    axes[0].spines[['top', 'right']].set_visible(False)
    metric_panel(axes[1], summary, clusters, 'mse', 'Prediction of hidden spike bins',
                 'Normalized MSE · lower is better', bands=False)
    metric_panel(axes[2], summary, clusters, 'median_r2', 'Trial-to-trial variation',
                 'Median neuron R² · higher is better')
    axes[1].legend(frameon=False, fontsize=9, loc='best')
    fig.suptitle('December 10 · Repulsion model · Joint decoder clusters', fontsize=17)
    fig.text(.5, .02, '79 held-out trials · 318 neurons · Training-only templates\n'
             'Shading: 95% range of 50 clustering refits (left); 2,000 held-out time-block bootstrap draws (right). Paired error intervals below.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .1, 1, .92))
    fig.savefig(output / 'stability_prediction_tradeoff.png', dpi=cfg.plot_dpi)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for group, label, color in [('continuous_model', 'Relative to full model', '#3855a5'),
                                 ('training_neuron_mean', 'Relative to neuron mean', '#b3681f')]:
        rows = paired[paired.comparator.eq(group)].copy()
        rows['k'] = rows.method.str[1:].astype(int)
        rows = rows.sort_values('k')
        axes[0, 0].plot(rows.k, rows.delta_mse, 'o-', label=label, color=color)
        axes[0, 0].fill_between(rows.k, rows.delta_mse_p025, rows.delta_mse_p975, color=color, alpha=.13)
    axes[0, 0].axhline(0, color='black', lw=.8)
    axes[0, 0].set(title='Paired prediction comparison', xlabel='Number of clusters (K)',
                   ylabel='Difference in normalized MSE\nBelow zero = better than reference', xticks=x)
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[0, 1].plot(x, clusters.compression_mse, 'o-', color=CLUSTER_COLOR)
    axes[0, 1].set(title='Loss of full-model response detail', xlabel='Number of clusters (K)',
                   ylabel='Template versus full-model MSE\nAll response bins · lower is better', xticks=x)
    metric_panel(axes[1, 0], summary, clusters, 'rare_mse', 'Infrequent-response neurons: prediction',
                 'Normalized MSE · lower is better', bands=False)
    metric_panel(axes[1, 1], summary, clusters, 'rare_median_r2', 'Infrequent-response neurons: trial variation',
                 'Median neuron R² · higher is better')
    for ax in axes.ravel():
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Where do additional clusters help?', fontsize=17)
    fig.text(.5, .02, 'Infrequent group: training-defined top quartile of spike concentration in the most active 10% of trials.\n'
             'Prediction bands use paired resampling of 10 held-out recording-time blocks; fitted model and templates are fixed.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, .95))
    fig.savefig(output / 'prediction_detail.png', dpi=cfg.plot_dpi)
    plt.close(fig)

    curves = pd.read_csv(output / 'response_templates.csv')
    colors = plt.get_cmap('tab10')
    template_files = []
    for k in cfg.clusters:
        ncols = min(k, 4)
        nrows = int(np.ceil(k / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 3.1 * nrows + 1),
                                 sharex=True, sharey=True, squeeze=False)
        for group, ax in enumerate(axes.ravel(), 1):
            if group > k:
                ax.set_visible(False)
                continue
            frame = curves[curves.k.eq(k) & curves.cluster.eq(group)]
            ax.plot(frame.time_s, frame.template, color=colors(group-1), lw=2, label='Training model template')
            ax.plot(frame.time_s, frame.heldout_model_mean, color=colors(group-1), lw=1.5, ls=':',
                    label='Held-out full-model mean')
            ax.plot(frame.time_s, frame.heldout_hidden_mean, color='#333333', lw=1.2, ls='--',
                    label='Held-out hidden spikes: mean')
            ax.axhline(0, color='#999999', lw=.5)
            ax.axvline(0, color='#999999', lw=.7)
            ax.set(title=f'Cluster {group} · {frame.validation_pairs.iloc[0]:,} held-out pairs',
                   xlim=(-.5, 3), xticks=[0, 1, 2, 3])
            ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'December 10 · K={k} response templates', fontsize=16)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .91), ncol=3,
                   frameon=False, fontsize=9)
        fig.supxlabel('Time from lick-bout onset (s)', y=.035)
        fig.supylabel('Baseline-relative firing / fixed neuron scale', x=.005)
        fig.tight_layout(rect=(.03, .08, 1, .84 if nrows == 1 else .86))
        name = f'response_templates_k{k}.png'
        fig.savefig(output / name, dpi=cfg.plot_dpi)
        plt.close(fig)
        template_files.append(name)
    best = clusters.mse.idxmin()
    table = clusters[['k', 'adjusted_rand_mean', 'mse', 'median_r2', 'rare_median_r2', 'compression_mse']]
    table = table.rename(columns={'adjusted_rand_mean': 'Mean stability ARI', 'mse': 'Hidden-bin MSE',
        'median_r2': 'Median trial R²', 'rare_median_r2': 'Infrequent median R²',
        'compression_mse': 'Compression MSE'})
    images = ''.join(f'<img src="{name}" alt="{name.replace("_", " ")}">' for name in template_files)
    html = f'''<!doctype html><meta charset="utf-8"><title>Cluster stability and prediction · K=2–8</title>
<style>body{{font:16px system-ui;max-width:1500px;margin:35px auto;padding:0 24px;line-height:1.5}}
img{{width:100%;margin:20px 0}}table{{border-collapse:collapse}}th,td{{padding:8px 14px;text-align:right;border-bottom:1px solid #ddd}}</style>
<h1>December 10: joint-cluster stability and spike prediction</h1>
<p>Repulsion model only, best checkpoint epoch 99. K=2–8 reuses the exact full-dimensional KMeans solutions
and 50 time-block stability refits from the existing sweep. No neural model was retrained.</p>
<p>Each template averages model-reconstructed responses of training neuron–trial members. Held-out membership
comes from the nearest latent centroid, without using the scored hidden spike bins. Predictions are evaluated
on the original fixed diagnostic masks: 444 training trials, 79 held-out trials, 318 neurons, 100 ms output bins.
Responses use the original baseline subtraction and training-derived fixed neuron scale; they are not per-curve z-scores.</p>
<p>The lowest observed cluster-template MSE is at {best.upper()} ({clusters.loc[best, 'mse']:.4f}),
compared with {summary.loc['training_neuron_mean', 'mse']:.4f} for each neuron's training mean and
{summary.loc['continuous_model', 'mse']:.4f} for the full model. Increasing K improves prediction,
but stability decreases overall. K=8 and K=7 have similar mean stability, with lower error at K=8.
The paired interval for K=8 versus the neuron mean includes zero: this does not yet establish improved
trial-specific prediction over that reference. Prediction here means reconstructing missing response
bins from visible population activity, not forecasting behavior.</p>
<img src="stability_prediction_tradeoff.png" alt="Stability and prediction by K">
{table.to_html(index=False, float_format=lambda value: f'{value:.4f}')}
<p>Neuron R² = 1 − hidden-bin squared error / error of that neuron's average training response.
The reference has R²=0. Scores first aggregate hidden bins per neuron, then weight neurons equally;
R² is summarized by its median. Compression MSE instead compares templates to full-model predictions in all bins.</p>
<img src="prediction_detail.png" alt="Paired prediction and infrequent neuron details">
<p>Prediction intervals resample the 10 held-out recording-time blocks 2,000 times with the same draws across
methods. They are conditional on the fitted model, templates, and diagnostic mask. Stability shading shows
the central 95% range across training-block refits, not a confidence interval on mean ARI. Validation trials
also selected the neural checkpoint and now inform K selection; these are validation results, not a new untouched test.</p>
<p><a href="summary.csv">Summary</a> · <a href="paired_comparisons.csv">Paired differences</a> ·
<a href="neuron_scores.csv">Per-neuron scores</a> · <a href="block_errors.csv">Block error sums</a> ·
<a href="response_templates.csv">Response curves</a> · <a href="assignments.csv">Neuron–trial memberships</a></p>
<h2>Response templates and held-out observations</h2>
<p>Black dashed curves average only hidden observed bins, after assignment using latent features.
They are evaluation summaries, not templates fitted to validation data. Cluster numbers are specific to each K
and do not identify the earlier R1–R6 response families. Comparable mean curves do not establish accurate
individual-trial reconstruction; the error and R² panels above measure that.</p>{images}'''
    (output / 'index.html').write_text(html)
    root = Path(cfg.source) / 'index.html'
    relative = output.relative_to(Path(cfg.source)) / 'index.html'
    if root.exists() and str(relative) not in root.read_text():
        root.write_text(root.read_text() + f'\n<p><a href="{relative}">Joint clusters K=2–8: stability and held-out response prediction</a></p>\n')
    print(f'Gallery: {output / "index.html"}', flush=True)
