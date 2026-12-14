"""Clean scientific summaries of the interleaved DUNL search."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf


def draw_splits(output):
    output = Path(output)
    trials = pd.read_csv(output/'trial_splits.csv')
    colors = dict(train='#4c956c', validation='#e4a547', test='#5479a8', purged='#d1d1d1')
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    labels = []
    for row, (recording, part) in enumerate(trials.groupby('recording_file', sort=False)):
        name = Path(recording).stem.split('_')
        labels.append(' · '.join(name[:2]))
        values = part.split.to_numpy()
        boundaries = np.r_[0, np.flatnonzero(values[1:] != values[:-1])+1, len(part)]
        for split, color in colors.items():
            spans = [(a/len(part), (b-a)/len(part)) for a, b in zip(boundaries[:-1], boundaries[1:])
                     if values[a] == split]
            ax.broken_barh(spans, (row-.32, .64), facecolors=color,
                           label=split.title() if row == 0 else None)
    ax.set(xlabel='Trial position within recording', yticks=np.arange(len(labels)),
           yticklabels=labels, xlim=(-.01, 1.01), title='Interleaved trial blocks')
    ax.invert_yaxis()
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0, labelsize=8)
    ax.legend(frameon=False, ncol=4, fontsize=9, loc='upper center', bbox_to_anchor=(.5, 1.18))
    fig.savefig(output/'trial_splits.png', dpi=180)
    plt.close(fig)


def draw(output):
    output = Path(output)
    cfg = OmegaConf.load(output/'config.yaml')
    table = pd.read_csv(output/'search_results.csv')
    groups = pd.read_csv(output/'validation_summary.csv')
    baselines = pd.read_csv(output/'baseline_validation.csv')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white'})
    draw_splits(output)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    ax = axes[0]
    screen = table[table.stage == 1]
    for length, part in screen.groupby('length'):
        best = part.sort_values('validation_mse').drop_duplicates('kernels').sort_values('kernels')
        ax.plot(best.kernels, best.validation_mse, 'o-', ms=4,
                label=f'{length*cfg.resolved.source_config.bin_size_s:.2f} s kernels')
    for name, label, color in [('unit_psth', 'Mean response', '.5')]:
        value = baselines.loc[baselines.method == name, 'mse'].iloc[0]
        ax.axhline(value, color=color, ls='--', lw=1, label=label)
    ax.set(xlabel='Number of kernels', ylabel='Validation MSE (noise normalized)',
           title='Kernel-count screen', xticks=list(cfg.kernel_counts))
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    seeded = groups[groups.seeds == 3]
    keys = ['kernels', 'length', 'sparsity']
    for key, part in seeded.groupby(keys):
        part = part.sort_values('steps')
        ax.errorbar(part.steps, part.validation_mse, yerr=part.seed_sd, fmt='o-', ms=4,
                    capsize=3, label=f'K={key[0]}, {key[1]*.05:.2f} s, λ={key[2]:g}')
    ax.set(xlabel='Inference steps', ylabel='Validation MSE (noise normalized)',
           title='Three-seed means ± SD', xticks=[100, 300, 1000])
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis='y', alpha=.15)
    fig.savefig(output/'validation_search.png', dpi=180)
    plt.close(fig)

    summary = pd.read_csv(output/'test_summary.csv').set_index('method')
    names = ['unit_psth', 'DUNL background', 'smoothing', 'psth_residual_smoothing', 'DUNL']
    labels = ['Mean response', 'DUNL background', 'Local smoothing', 'Mean + local smoothing', 'DUNL']
    fig, ax = plt.subplots(figsize=(6.5, 3.3), constrained_layout=True)
    for i, name in enumerate(names):
        ax.plot(summary.loc[name, 'mse'], i, 'o', ms=8,
                color='#26836c' if name == 'DUNL' else '#7a8490')
    ax.set(yticks=np.arange(len(names)), yticklabels=labels,
           xlabel='Hidden-bin test MSE (noise normalized)', title='Interleaved test trials')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.15)
    fig.savefig(output/'test_performance.png', dpi=180)
    plt.close(fig)

    kernels = pd.read_csv(output/'kernels.csv')
    count = len(kernels.columns)-1
    columns = min(4, count)
    rows = int(np.ceil(count/columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.7*columns, 1.9*rows),
                              sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    for i, ax in enumerate(axes.flat):
        if i >= count:
            ax.set_visible(False)
            continue
        ax.axhline(0, color='.7', lw=.7)
        ax.plot(kernels.lag_s, kernels.iloc[:, i+1], color='#26836c', lw=1.8)
        ax.set_title(f'Kernel {i+1}', fontsize=11)
        ax.grid(axis='y', alpha=.12)
    fig.supxlabel('Lag (s)', fontsize=11)
    fig.supylabel('Kernel weight', fontsize=11)
    fig.savefig(output/'kernels.png', dpi=180)
    plt.close(fig)

    selected = cfg.resolved.selected
    cache = Path(cfg.resolved.cache)
    from src.experiments.responses.dunl_search_fit import candidate_name
    fig, ax = plt.subplots(figsize=(5.5, 3.3), constrained_layout=True)
    for seed in cfg.seeds:
        spec = dict(selected)
        spec['seed'] = seed
        history = pd.read_csv(cache/(candidate_name(spec)+'_history.csv'))
        ax.plot(history.epoch, history.validation_mse, label=f'Seed {seed}', lw=1.5)
    ax.set(xlabel='Epoch', ylabel='Validation MSE (noise normalized)', title='Selected configuration')
    ax.grid(axis='y', alpha=.15)
    ax.legend(frameon=False)
    fig.savefig(output/'selected_learning_curves.png', dpi=180)
    plt.close(fig)
