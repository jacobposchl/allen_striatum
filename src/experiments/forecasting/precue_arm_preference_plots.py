"""Pre-cue state colors and held-out arm preference readouts."""
import numpy as np

TITLES = dict(reward_probabilityL='Left reward probability', reward_probabilityR='Right reward probability',
              probability_difference='Probability advantage: right − left',
              past10_right_fraction='Right choices in preceding 10 trials',
              past10_reward_fraction='Rewards in preceding 10 trials', choice='Upcoming choice',
              higher_probability_side='Higher-probability side')
COLORS = dict(dynamic='#1378a4', untrained='#8c949b', time='#bc8c40', history='#7955a0',
              rate_speed='#2f9670', history_dynamic='#d05b54', fit_mean='#42464a')
LABELS = dict(dynamic='Pre-cue\nlatent', untrained='Untrained\nlatent', time='Time', history='History\n+ time',
              rate_speed='Rate\n+ speed', history_dynamic='History/time\n+ latent', fit_mean='Fit-set\nmean')


def plot_results(table, scores, neighbors, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    columns = ['reward_probabilityL', 'reward_probabilityR', 'probability_difference',
               'past10_right_fraction', 'choice', 'goCue_start_time']
    titles = dict(TITLES, goCue_start_time='Time within behavior (minutes)')
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=True)
    points = table.iloc[np.random.default_rng(0).permutation(len(table))]
    for ax, column in zip(axes.flat, columns):
        values = points[column].to_numpy()
        if column == 'goCue_start_time':
            values = values / 60
        kwargs = dict(cmap='viridis')
        if column == 'probability_difference':
            kwargs = dict(cmap='RdBu_r', vmin=-.6, vmax=.6)
        elif column == 'choice':
            kwargs = dict(cmap=ListedColormap(['#377eb8', '#e58632']), vmin=-.5, vmax=1.5)
        elif column in ['reward_probabilityL', 'reward_probabilityR', 'past10_right_fraction']:
            kwargs.update(vmin=0, vmax=1)
        ax.scatter(points.precue_umap_1, points.precue_umap_2, c='#d2d2d2', s=16)
        scatter = ax.scatter(points.precue_umap_1, points.precue_umap_2, c=values, s=20, **kwargs)
        ax.set(title=titles[column], xticks=[], yticks=[], aspect='equal')
        ax.spines[:].set_visible(False)
        bar = fig.colorbar(scatter, ax=ax, orientation='horizontal', fraction=.06, pad=.03)
        if column == 'choice':
            bar.set_ticks([0, 1], labels=['Left', 'Right'])
    fig.suptitle('December 10 · strictly pre-cue population states\n'
                 'Each dot: 1 s before cue · same pre-cue UMAP in every panel · 523 valid trials', fontsize=15)
    fig.savefig(output / 'precue_arm_preference_umap.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for ax, target in zip(axes.flat, TITLES):
        if target == 'higher_probability_side':
            break
        subset = scores.loc[scores.target.eq(target)]
        metric = 'balanced_accuracy' if target == 'choice' else 'r2'
        for x, row in enumerate(subset.itertuples()):
            low, high = getattr(row, metric+'_low'), getattr(row, metric+'_high')
            value = getattr(row, metric)
            color = COLORS[row.representation]
            ax.plot([x, x], [low, high], color=color, lw=2)
            ax.scatter(x, value, color=color, s=35, zorder=3)
            ax.annotate(f'{value:.2f}', (x, value), xytext=(4, 5), textcoords='offset points', fontsize=8)
        ax.set_xticks(range(len(subset)), [LABELS[x] for x in subset.representation], fontsize=8)
        ax.axhline(.5 if target == 'choice' else 0, color='#777', ls='--', lw=1)
        ax.set(title=f'{TITLES[target]}\n{int(subset.fit_trials.iloc[0])} fit / {int(subset.test_trials.iloc[0])} test',
               ylabel='Balanced accuracy' if target == 'choice' else 'Held-out R²')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Dec 10 · readouts from the second BEFORE the cue\n'
                 'Original held-out segments · regularization selected on fit segments · pointwise 95% test-block intervals', fontsize=14)
    fig.savefig(output / 'precue_probe_scores.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), constrained_layout=True)
    for ax, target in zip(axes, neighbors.target.unique()):
        subset = neighbors.loc[neighbors.target.eq(target)]
        for x, row in enumerate(subset.itertuples()):
            color = COLORS[row.representation]
            ax.plot([x, x], [row.ci_low, row.ci_high], color=color, lw=2)
            ax.scatter(x, row.enrichment, color=color, s=35)
            ax.annotate(f'{row.enrichment:.2f}×\nq={row.shift_q_bh:.3f}', (x, row.enrichment),
                        xytext=(0, 9), textcoords='offset points', ha='center', fontsize=8)
        ax.set_xticks(range(len(subset)), [LABELS[x] for x in subset.representation], fontsize=9)
        ax.axhline(1, color='#777', ls='--', lw=1)
        ax.set(title=TITLES[target], ylabel='Same-label enrichment / local baseline')
        ax.margins(y=.25)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Pre-cue neighbors in original 32D space · references 2–10 minutes away\n'
                 'k = 10 · local prevalence baseline · q: local block label rotations, BH across 12 comparisons', fontsize=13)
    fig.savefig(output / 'precue_neighbor_enrichment.png', dpi=180, facecolor='white')
    plt.close(fig)
