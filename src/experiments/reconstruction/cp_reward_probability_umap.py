"""Left/right choice views of fixed UMAP positions with scheduled probabilities."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf


def run(source):
    cfg = OmegaConf.load(source / 'config.yaml')
    points = pd.read_csv(source / 'joint_coordinates.csv')
    points = points.loc[points.region.eq('CP')].copy()
    trials = pd.read_csv(source.parent / 'recordings/2024-12-10/trials.csv')
    if trials.stored_trial_index.duplicated().any() or points.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Expected unique trials and neuron–trial coordinates.')
    metadata = trials.set_index('stored_trial_index')
    np.testing.assert_array_equal(points.condition, points.stored_trial_index.map(metadata.condition))
    for column in ['reward_probabilityL', 'reward_probabilityR']:
        points[column] = points.stored_trial_index.map(metadata[column])
    points['chosen_reward_probability'] = np.where(points.choice.eq('Left'),
        points.reward_probabilityL, points.reward_probabilityR)
    points['chosen_reward_probability'] = points.chosen_reward_probability.round(6)
    colors = {.1: '#440154', .4: '#21918c', .7: '#fde725'}
    if not points.choice.isin(['Left', 'Right']).all() or not points.chosen_reward_probability.isin(colors).all():
        raise ValueError('Unknown choice or missing/unexpected probability.')
    if len(points) != points.unit_id.nunique() * len(trials):
        raise ValueError('Incomplete CP neuron–trial coverage.')
    output = source / 'cp_chosen_reward_probability'
    output.mkdir(exist_ok=True)
    trial_colors = points[['stored_trial_index', 'choice', 'condition', 'chosen_reward_probability']].drop_duplicates('stored_trial_index')
    trial_colors.to_csv(output / 'trial_colors.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), sharex=True, sharey=True)
    for ax, choice in zip(axes, ['Left', 'Right']):
        selected = points[points.choice.eq(choice)].sample(frac=1, random_state=int(cfg.seed))
        ax.scatter(selected.umap_1, selected.umap_2,
            c=selected.chosen_reward_probability.map(colors), s=1.6, alpha=.75, linewidths=0,
            rasterized=True)
        ax.set_title(f'{choice} choice · {selected.stored_trial_index.nunique()} trials', fontsize=16)
        ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    # Both panels retain the original joint UMAP coordinates and identical limits.
    for column, setter in [('umap_1', 'set_xlim'), ('umap_2', 'set_ylim')]:
        low, high = points[column].min(), points[column].max()
        padding = .04 * (high - low)
        getattr(axes[0], setter)(low - padding, high + padding)
    handles = [Line2D([], [], marker='o', linestyle='', markerfacecolor=color,
        markeredgecolor='none', markersize=9, label=f'{probability:.1f}') for probability, color in colors.items()]
    fig.legend(handles=handles, title='Chosen-spout reward probability', loc='upper center',
        bbox_to_anchor=(.5, .88), ncol=3, frameon=False, fontsize=12, title_fontsize=12)
    fig.suptitle('December 10 · CP joint representation\n1 dot = 1 neuron in 1 trial', fontsize=18, y=.98)
    fig.subplots_adjust(left=.045, right=.99, bottom=.08, top=.73, wspace=.12)
    fig.savefig(output / 'left_right_probability_umap.png', dpi=220)
    plt.close(fig)
    print(trial_colors.groupby(['choice', 'chosen_reward_probability']).size().to_string())
    print(f'{len(points):,} points; coordinates unchanged; both outcomes included.')
    print((output / 'left_right_probability_umap.png').resolve())
