"""Training versus distributed held-out-trial reconstruction diagnostics."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.reconstruction.pooled_data import CONDITIONS


def split_plot(output):
    trials = pd.read_csv(output / 'trial_split.csv')
    fig, axes = plt.subplots(2, 1, figsize=(13, 5.5), constrained_layout=True)
    colors = {'train': '#cbd5e1', 'validation': '#7c3aed', 'purged': '#f59e0b'}
    for split, color in colors.items():
        rows = trials[trials.split.eq(split)]
        if len(rows):
            axes[0].scatter(rows.recording_minute, pd.Categorical(rows.condition, categories=CONDITIONS).codes,
                            marker='|', s=110, color=color, label=f'{split.title()} ({len(rows)})')
    axes[0].set(yticks=range(4), yticklabels=[c.replace('_', ' · ').title() for c in CONDITIONS],
                xlabel='Recording time (min)', title='Short held-out blocks distributed across recording time')
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5, 1.34), ncol=3)
    counts = pd.crosstab(trials.time_segment, trials.split).reindex(columns=['train', 'validation', 'purged'], fill_value=0)
    bottom = np.zeros(len(counts))
    for split, color in colors.items():
        axes[1].bar(counts.index + 1, counts[split], bottom=bottom, color=color, label=split)
        bottom += counts[split].to_numpy()
    axes[1].set(xlabel='Equal-duration segment of recording', ylabel='Trials', xticks=counts.index + 1)
    fig.savefig(output / 'trial_split.png', dpi=150)
    plt.close(fig)


def validation_loss_plot(history, output, session='December 10'):
    table = pd.DataFrame(history)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for prefix, label, color in [('', 'Training trials', '#2563eb'), ('validation_', 'Held-out trials', '#7c3aed')]:
        axes[0, 0].plot(table.epoch, table[prefix + 'diagnostic_mse'], label=label, color=color)
        axes[0, 1].plot(table.epoch, table[prefix + 'trial_variation_r2'], label=label, color=color)
        axes[1, 0].plot(table.epoch, table[prefix + 'infrequent_trial_variation_r2'], label=label, color=color)
    for metric, label in [('trial_variation_r2', 'Full response'), ('temporal_shape_r2', 'Temporal shape'),
                          ('trial_rate_r2', 'Mean response rate')]:
        axes[1, 1].plot(table.epoch, table['validation_' + metric], label=label)
    best = table.loc[table.validation_diagnostic_mse.idxmin()]
    titles = ['Reconstruction error on fixed masks', 'Median trial-variation R²',
              'Infrequent-response neurons: median R²', 'Held-out response components: median R²']
    for ax, title in zip(axes.flat, titles):
        ax.axvline(best.epoch, color='#64748b', ls=':', lw=1)
        ax.set(title=title, xlabel='Epoch')
        ax.grid(alpha=.18)
        ax.legend(fontsize=9)
    axes[0, 0].set_ylabel('Mean normalized masked MSE')
    for ax in [axes[0, 1], axes[1, 0], axes[1, 1]]:
        ax.axhline(0, color='#94a3b8', lw=.7)
        ax.set_ylabel('R² relative to training-trial mean response')
    fig.suptitle(f'{session} · Distributed trial validation · Best validation error at epoch {int(best.epoch)}', fontsize=15)
    fig.savefig(output / 'loss_curves.png', dpi=150)
    plt.close(fig)
