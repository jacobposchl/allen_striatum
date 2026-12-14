"""Show performance and predictive gains for every recording and animal."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_results(records, metrics, animals, output):
    colors = ['#3977a8', '#bd7934', '#5d9271', '#956ca6']
    palette = dict(zip(sorted(records.animal.unique()), colors))
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), sharey=True, layout='constrained',
                             gridspec_kw={'width_ratios': [1, 1.2, 1.7]})
    labels = []
    for i, row in enumerate(records.itertuples()):
        color = palette[row.animal]
        date = row.recording_file.split('_')[1]
        labels.append(f'{row.animal}  ·  {date}')
        axes[0].scatter(100 * row.response_fraction, i, color=color, s=42)
        axes[1].errorbar(row.reward_vs_random_ratio, i,
                        xerr=[[row.reward_vs_random_ratio - row.reward_vs_random_low],
                              [row.reward_vs_random_high - row.reward_vs_random_ratio]],
                        fmt='o', color=color, capsize=2, markersize=5)
        if row.status == 'evaluated':
            axes[2].errorbar(row.shape_gain_nats, i,
                            xerr=[[row.shape_gain_nats - row.gain_ci_low],
                                  [row.gain_ci_high - row.shape_gain_nats]],
                            fmt='o', color=color, capsize=2, markersize=5)
    axes[0].set_yticks(range(len(records)), labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(70, 101)
    axes[0].set_xlabel('Trials with a response (%)')
    axes[1].axvline(1, color='.65', lw=1, ls='--')
    axes[1].set_xlabel('Rewards / random-policy rewards')
    axes[2].axvline(0, color='.65', lw=1, ls='--')
    axes[2].set_xlabel('Shape gain over behavior + rate\n(nats / next choice; positive is better)')
    for ax, title in zip(axes, ['Engagement', 'Reward collection', 'Held-out prediction']):
        ax.set_title(title, fontsize=12)
        ax.grid(axis='x', color='.92')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    fig.savefig(output / 'performance_and_prediction.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), layout='constrained')
    order = ['constant', 'behavior', 'rate', 'shape']
    grouped = metrics.groupby(['animal', 'model']).log_loss.mean().unstack().reindex(columns=order)
    for animal, row in grouped.iterrows():
        axes[0].plot(range(4), row, 'o-', color=palette[animal], label=str(animal), ms=4)
        gain = animals.loc[animal, 'shape_gain_nats']
        axes[1].scatter(animals.loc[animal, 'reward_vs_random_ratio'], gain,
                        color=palette[animal], s=50)
        axes[1].annotate(str(animal), (animals.loc[animal, 'reward_vs_random_ratio'], gain),
                         xytext=(5, 4), textcoords='offset points', fontsize=8)
    axes[0].set_xticks(range(4), ['Side bias', 'Behavior', '+ Rate', '+ Shape'])
    axes[0].set_ylabel('Held-out log loss (lower is better)')
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[1].axhline(0, color='.65', lw=1, ls='--')
    axes[1].axvline(1, color='.65', lw=1, ls='--')
    axes[1].set_xlabel('Rewards / random-policy rewards')
    axes[1].set_ylabel('Additional shape gain (nats / choice)')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(color='.93')
        ax.set_axisbelow(True)
    fig.savefig(output / 'animal_model_comparison.png', dpi=180)
    plt.close(fig)
