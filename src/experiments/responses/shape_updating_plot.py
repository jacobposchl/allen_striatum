"""Behavioral validation and conditional response-shape results."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_results(records, neural, trials, population, curves, cfg, output):
    palette = dict(zip(sorted(records.animal.unique()), ['#3977a8', '#bd7934', '#5d9271', '#956ca6']))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.6), sharey=True, layout='constrained')
    labels = []
    for i, row in enumerate(records.itertuples()):
        color = palette[row.animal]
        labels.append(f'{row.animal} · {row.recording_file.split("_")[1]}')
        for ax, prefix, scale in zip(axes, ['reward_stay', 'reward_history_gain', 'value_model_gain'], [100, 1, 1]):
            value = getattr(row, 'reward_stay_contrast' if prefix == 'reward_stay' else prefix)
            low = getattr(row, prefix + '_low')
            high = getattr(row, prefix + '_high')
            ax.errorbar(scale * value, i, xerr=[[scale * (value - low)], [scale * (high - value)]],
                        fmt='o', ms=5, color=color, capsize=2)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    for ax, title, xlabel in zip(axes,
            ['Effect of reward on staying', 'Does reward history help?', 'Does the value model help?'],
            ['Reward − omission stay probability (pp)', 'Gain over choice history (nats / choice)',
             'Gain over choice history (nats / choice)']):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.axvline(0, color='.6', ls='--', lw=1)
        ax.grid(axis='x', color='.92')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    fig.savefig(output / 'reward_learning_validation.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for i, name in enumerate(['expectation', 'observed_next_switch']):
        data = neural[neural.association == name]
        for j, (animal, group) in enumerate(data.groupby('animal')):
            values = group.heldout_error_reduction.to_numpy() * 100
            jitter = np.random.default_rng(int(animal)).uniform(-.14, .14, len(values))
            axes[i].scatter(j + jitter, values, s=8, alpha=.25, color=palette[animal], linewidths=0)
            record = group.groupby('recording_file').heldout_error_reduction.mean()
            axes[i].scatter(j, 100 * record.mean(), s=65, marker='D', color=palette[animal], edgecolor='white', zorder=4)
        axes[i].set_xticks(range(4), [str(a) for a in sorted(records.animal.unique())])
        axes[i].set_title(['Model-derived value and shape', 'Observed next stay/switch and shape'][i], fontsize=11)
        axes[i].set_ylabel('Held-out shape-error reduction (%)')
        axes[i].axhline(0, color='.6', ls='--', lw=1)
        axes[i].spines[['top', 'right']].set_visible(False)
        axes[i].grid(axis='y', color='.93')
    fig.savefig(output / 'shape_updating_validation.png', dpi=180)
    plt.close(fig)
    # Observed stays are descriptive; quantile bins are within recording and outcome.
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True, layout='constrained')
    for ax, animal in zip(axes, sorted(records.animal.unique())):
        data = trials[trials.animal == animal]
        for reward, color, label in [(1, '#3977a8', 'Reward'), (0, '#bd7934', 'Omission')]:
            groups = []
            for _, group in data[data.rewarded == reward].groupby('recording_file'):
                values = group.expected_value.to_numpy()
                ranks = np.argsort(np.argsort(values)) / max(len(values) - 1, 1)
                bins = np.minimum((ranks * 3).astype(int), 2)
                groups.append([1 - group.loc[bins == j, 'target_switch'].mean() for j in range(3)])
            means = np.nanmean(groups, axis=0)
            ax.plot(range(3), means * 100, 'o-', ms=4, color=color, label=label)
        ax.set_xticks(range(3), ['Low', 'Mid', 'High'])
        ax.set_xlabel('Estimated pre-outcome value')
        ax.set_title(str(animal), color=palette[animal])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='.93')
    axes[0].set_ylabel('Next-trial stay (%)')
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(output / 'stay_by_expected_value.png', dpi=180)
    plt.close(fig)
