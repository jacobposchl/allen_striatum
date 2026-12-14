"""Figures for scheduled reward-probability readouts."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


NAMES = {
    'constant': 'Training mean',
    'task': 'Choice + outcome',
    'context': 'Choice/outcome + movement + time',
    'trial_latent': 'Trial latent',
    'joint_mean': 'Joint · average across neurons',
    'joint_shared': 'Joint · shared neuron–trial probe',
    'context_joint': 'Joint shared probe + controls',
}


def plot_results(summary, predictions, neurons, trials, output, cfg):
    for evaluation, title in [('probability_block_cv', 'Whole probability blocks held out'),
                              ('original_validation', 'Original 79 reconstruction-validation trials'),
                              ('shuffled_trial_cv', 'Shuffled trial folds · Within-block interpolation')]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True, constrained_layout=True)
        for ax, side in zip(axes, ['left', 'right']):
            values = summary[(summary.evaluation == evaluation) & summary.side.eq(side)].set_index('model').loc[list(NAMES)]
            for i, row in enumerate(values.itertuples()):
                color = '#2878a1' if row.Index.startswith('joint') else '#7c4fa1' if row.Index == 'context_joint' else '#888888'
                ax.plot([row.r2_lower, row.r2_upper], [i, i], color=color, lw=2)
                ax.scatter(row.r2, i, s=55, c=color, zorder=3)
                ax.annotate(f'{row.r2:.2f}', (row.r2, i), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=9)
            ax.axvline(0, c='#aaa', ls='--', lw=1)
            ax.set(yticks=np.arange(len(NAMES)), yticklabels=list(NAMES.values()),
                xlabel='Held-out trial R²', title=f'{side.title()} spout reward probability', ylim=(len(NAMES) - .4, -.7))
            ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'December 10 · Reward probability decoding\n{title}', fontsize=15)
        fig.supxlabel('Intervals: 95% probability-block bootstrap of fixed predictions', fontsize=10)
        fig.savefig(output / f'{evaluation}_decoding.png', dpi=int(cfg.dpi))
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True, constrained_layout=True)
    selected_models = ['task', 'trial_latent', 'joint_mean', 'joint_shared', 'context_joint']
    for ax, side in zip(axes, ['left', 'right']):
        for evaluation, color, offset, label in [('probability_block_cv', '#2878a1', -.12, 'Whole blocks held out'),
                                                ('shuffled_trial_cv', '#d48a2d', .12, 'Shuffled trials')]:
            rows = summary[summary.side.eq(side) & summary.evaluation.eq(evaluation)].set_index('model').loc[selected_models]
            ax.scatter(rows.r2, np.arange(len(rows)) + offset, s=45, color=color, label=label)
            for i, row in enumerate(rows.itertuples()):
                ax.annotate(f'{row.r2:.2f}', (row.r2, i + offset), xytext=(5, 0),
                    textcoords='offset points', va='center', fontsize=9)
        ax.axvline(0, color='#aaa', ls='--', lw=1)
        ax.set(yticks=np.arange(len(selected_models)), yticklabels=[NAMES[m] for m in selected_models],
            xlabel='Held-out trial R²', title=f'{side.title()} spout', ylim=(len(selected_models) - .5, -.5))
        ax.margins(x=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False, loc='lower left', fontsize=9)
    fig.suptitle('December 10 · Does reward-probability decoding transfer across blocks?', fontsize=15)
    fig.savefig(output / 'validation_comparison.png', dpi=int(cfg.dpi))
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, sharey=True, constrained_layout=True)
    for ax, side in zip(axes, ['left', 'right']):
        data = predictions[(predictions.evaluation == 'probability_block_cv') & predictions.side.eq(side)]
        wide = data.pivot(index='trial_row', columns='model', values='prediction').sort_index()
        truth = data.drop_duplicates('trial_row').set_index('trial_row').loc[wide.index, 'observed']
        x = trials.iloc[wide.index].stored_trial_index.to_numpy() + 1
        ax.step(x, truth, where='mid', c='black', lw=2, label='Scheduled probability', zorder=4)
        ax.plot(x, wide.context, color='#aaa', lw=.9, alpha=.8, label='Behavior + time controls')
        ax.plot(x, wide.joint_shared, color='#2878a1', lw=1.1, label='Shared joint probe · neuron mean')
        ax.set(title=f'{side.title()} spout', ylabel='Reward probability', yticks=[.1, .4, .7])
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False, ncol=3, fontsize=10)
    axes[1].set_xlabel('Original trial number')
    fig.suptitle('December 10 · Scheduled versus decoded reward probabilities\nAll plotted predictions hold out the entire probability block', fontsize=15)
    fig.savefig(output / 'probability_timecourses.png', dpi=int(cfg.dpi))
    plt.close(fig)

    frame = neurons[neurons.evaluation == 'probability_block_cv']
    wide = frame.pivot(index='unit_id', columns='side', values='r2')
    labels = frame.drop_duplicates('unit_id').set_index('unit_id').loc[wide.index, 'cell_type']
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    for label, color in [('Unlabeled', '#bdbdbd'), ('D1', '#2860ed'), ('D2', '#dc8000')]:
        selected = labels.eq(label)
        ax.scatter(wide.loc[selected, 'left'], wide.loc[selected, 'right'], c=color, s=32, alpha=.75, label=f'{label} (n={selected.sum()})')
    ax.axhline(0, color='#aaa', ls='--', lw=1)
    ax.axvline(0, color='#aaa', ls='--', lw=1)
    ax.set(xlabel='Left probability · held-out R²', ylabel='Right probability · held-out R²',
        title='CP neuron–trial representations\nOne shared linear probe · 1 dot = 1 neuron')
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output / 'per_neuron_probability_decoding.png', dpi=int(cfg.dpi))
    plt.close(fig)
