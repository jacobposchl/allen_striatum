"""Compare a completed weighted pilot against its matched unweighted baseline."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import torch

from src.experiments.tuning.rate_diagnostics import run as diagnose, GROUPS
from src.experiments.tuning.anchor_weighting_readouts import extract_neuron_features, evaluate_readouts


def compare_diagnostics(baseline, weighted, output):
    identity_columns = ['recording', 'pair', 'unit_id', 'pair_seed', 'start_a_s', 'start_b_s', 'count_a', 'count_b']
    original = pd.read_csv(baseline / 'anchor_observations.csv')
    updated = pd.read_csv(weighted / 'anchor_observations.csv')
    pd.testing.assert_frame_equal(original[identity_columns], updated[identity_columns])
    thinning_columns = ['recording', 'pair', 'unit_id', 'keep_fraction', 'count_a', 'count_b']
    old_thinning = pd.read_csv(baseline / 'thinning_observations.csv')
    new_thinning = pd.read_csv(weighted / 'thinning_observations.csv')
    pd.testing.assert_frame_equal(old_thinning[thinning_columns], new_thinning[thinning_columns])
    summaries, paired = [], []
    for name, folder in [('baseline', baseline), ('weighted', weighted)]:
        rows = pd.read_csv(folder / 'recording_summary.csv')
        rows['model'] = name
        summaries.append(rows)
    sessions = pd.concat(summaries, ignore_index=True)
    sessions.to_csv(output / 'matched_recording_metrics.csv', index=False)
    columns = ['retrieval', 'embedding_retrieval', 'excess_cosine', 'embedding_excess_cosine', 'loss']
    for rate_group in GROUPS:
        old = sessions.query("model == 'baseline' and rate_group == @rate_group").set_index('recording')
        new = sessions.query("model == 'weighted' and rate_group == @rate_group").set_index('recording').loc[old.index]
        for column in columns:
            delta = new[column] - old[column]
            paired.append(dict(rate_group=rate_group, metric=column, baseline=old[column].mean(),
                               weighted=new[column].mean(), mean_change=delta.mean(),
                               improved_recordings=int((delta < 0 if column == 'loss' else delta > 0).sum()),
                               recordings=len(delta)))
    pd.DataFrame(paired).to_csv(output / 'diagnostic_comparison.csv', index=False)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, field, title in zip(axes.flat[:3], ['retrieval', 'embedding_retrieval', 'excess_cosine'],
                               ['Contrastive retrieval', 'Embedding retrieval', 'Positive minus mean-negative cosine']):
        for name, color in [('baseline', '#555555'), ('weighted', '#0072b2')]:
            part = sessions.loc[sessions.model.eq(name)].groupby('rate_group')[field].mean().reindex(GROUPS)
            ax.plot(np.arange(3), part * (100 if 'retrieval' in field else 1), '-o', color=color, label=name)
        ax.set(title=title, xticks=np.arange(3), xticklabels=['<1 Hz', '1–5 Hz', '≥5 Hz'],
               ylabel='Accuracy (%)' if 'retrieval' in field else 'Cosine difference')
        ax.legend(frameon=False)
    for name, folder, color in [('baseline', baseline, '#555555'), ('weighted', weighted, '#0072b2')]:
        thin = pd.read_csv(folder / 'thinning_recording_summary.csv')
        values = thin.groupby('keep_fraction').retrieval.mean().sort_index(ascending=False)
        axes[1, 1].plot(np.arange(len(values)), values * 100, '-o', color=color, label=name)
    axes[1, 1].set(title='Matched spike-thinning control', ylabel='Retrieval accuracy (%)',
                    xlabel='Spikes retained (%)', xticks=np.arange(len(values)), xticklabels=[f'{v * 100:g}' for v in values.index])
    axes[1, 1].legend(frameon=False)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
    fig.suptitle('NuCLR: baseline versus 2× weight for low-rate anchors', fontsize=20)
    fig.text(.5, .02, 'Fresh 10-epoch runs with the same initialization seed and sampling settings. Evaluation replays identical windows and populations.\n'
             'Equal-recording means across the 25 pretraining recordings; this is a single-seed pilot.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .95))
    fig.savefig(output / 'anchor_weighting_comparison.png', dpi=180)
    plt.close(fig)


def plot_readouts(results, output):
    groups = ['all', 'low', 'medium', 'high']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, task in zip(axes, ['cell_type', 'region']):
        for method, color in [('baseline', '#555555'), ('weighted', '#0072b2'), ('rate_only', '#d55e00')]:
            part = results.query('task == @task and method == @method').groupby('rate_group').auc.mean().reindex(groups)
            ax.plot(np.arange(4), part, '-o', label=method, color=color)
        ax.set(title='D1 versus D2' if task == 'cell_type' else 'CP versus ACB', ylabel='Held-out-neuron AUROC',
               xticks=np.arange(4), xticklabels=['All rates', '<1 Hz', '1–5 Hz', '≥5 Hz'], ylim=(0, 1))
        ax.axhline(.5, color='#888888', ls='--', lw=1)
        ax.legend(frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Biological readouts from matched neuron embeddings', fontsize=18)
    fig.text(.5, .025, 'Nested neuron-level cross-validation within each eligible recording; regularization selected on training neurons.\n'
             'Readouts fit all firing rates, then scored by rate group. Equal-recording means; inspect CSV for small subgroup counts.\n'
             'Encoder pretrained on these recordings. Neuron features average sampled window embeddings, including silent windows.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .19, 1, .93))
    fig.savefig(output / 'biological_readout_comparison.png', dpi=180)
    plt.close(fig)


def run(baseline_run, weighted_run):
    torch.set_num_threads(4)
    baseline_run, weighted_run = Path(baseline_run), Path(weighted_run)
    output = weighted_run / 'comparison'
    output.mkdir(exist_ok=True)
    baseline = baseline_run / 'rate_diagnostics'
    weighted = weighted_run / 'rate_diagnostics'
    cfg = OmegaConf.load(baseline / 'config.yaml')
    cfg.training_run = str(weighted_run)
    cfg.checkpoint = str(weighted_run / 'ckpt/epoch_0010.pt')
    cfg.output = str(weighted)
    diagnose(cfg)
    compare_diagnostics(baseline, weighted, output)
    features = {}
    for name, directory in [('baseline', baseline_run), ('weighted', weighted_run)]:
        units, values = extract_neuron_features(directory / 'ckpt/epoch_0010.pt', baseline,
                                                output / 'cache' / name)
        if name == 'baseline':
            reference_units = units
        else:
            pd.testing.assert_frame_equal(reference_units, units)
        features[name] = values
    results = evaluate_readouts(reference_units, features, output)
    plot_readouts(results, output)
    print(pd.read_csv(output / 'diagnostic_comparison.csv').query("metric == 'retrieval'").to_string(index=False), flush=True)
    print(results.groupby(['task', 'method', 'rate_group']).auc.mean().to_string(), flush=True)
    print(f'Saved matched comparison to {output}', flush=True)
