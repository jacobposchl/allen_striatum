"""Chance-normalized local agreement and neighbor-count sensitivity figures."""
import numpy as np

from src.experiments.forecasting.cue_reward_neighbors import SPACES


def plot_results(scores, output, primary, targets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    selected = scores.loc[((scores.target.eq('past10_reward_count') & scores.tolerance.eq(1)) |
                           (~scores.target.eq('past10_reward_count') & scores.tolerance.eq(0)))].copy()
    colors = {'dynamic': '#186e9c', 'umap': '#c07523', 'untrained_dynamic': '#969da5', 'time': '#755799'}
    exclusions = sorted(selected.excluded_trial_distance.unique())
    for scope, label in [('all_trials', 'All plotted trials'), ('held_out', 'Test queries → probe-fit neighbors')]:
        rows, columns = (1, 3) if len(targets) == 3 else (2, 2)
        fig, axes = plt.subplots(rows, columns, figsize=(16, 5.6) if rows == 1 else (13, 8.5),
                                 constrained_layout=True, squeeze=False)
        for axis, (target, title) in zip(axes.flat, targets.items()):
            data = selected.loc[selected.target.eq(target) & selected.scope.eq(scope) & selected.neighbors.eq(primary)]
            for i, (space, legend) in enumerate(SPACES.items()):
                subset = data.loc[data.space.eq(space)].set_index('excluded_trial_distance').loc[exclusions]
                x = np.arange(len(exclusions)) + (i - 1.5) * .16
                axis.scatter(x, subset.enrichment, color=colors[space], s=42, label=legend, zorder=3)
                axis.vlines(x, subset.enrichment_ci_low, subset.enrichment_ci_high, color=colors[space], linewidth=1.4)
            axis.axhline(1, color='black', linestyle='--', linewidth=1)
            axis.set(title=title + (' (within ±1 reward)' if target == 'past10_reward_count' else ' (exact match)'),
                     ylabel='Neighbor agreement / chance', xlim=(-.5, len(exclusions)-.5))
            axis.set_xticks(range(len(exclusions)), [('Exclude self' if scope == 'all_trials' else 'No time exclusion') if x == 0
                                                     else f'Exclude ±{x} trials' for x in exclusions])
            axis.spines[['top', 'right']].set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False)
        fig.suptitle(f'December 10 · {label} · {primary} nearest neighbors\n'
                     '1× = eligible-pool chance; bars = 95% query temporal-block bootstrap intervals',
                     fontsize=13 if len(targets) == 3 else 15)
        fig.savefig(output / f'neighbor_enrichment_{scope}.png', dpi=180, facecolor='white')
        plt.close(fig)

    fig, axes = plt.subplots(2, len(targets), figsize=(4.25 * len(targets), 8),
                             sharey='col', constrained_layout=True, squeeze=False)
    for column, (target, title) in enumerate(targets.items()):
        for row, scope in enumerate(['all_trials', 'held_out']):
            axis = axes[row, column]
            data = selected.loc[selected.target.eq(target) & selected.scope.eq(scope)]
            for space in ['dynamic', 'umap']:
                for exclusion in exclusions:
                    subset = data.loc[data.space.eq(space) & data.excluded_trial_distance.eq(exclusion)].sort_values('neighbors')
                    axis.plot(subset.neighbors, subset.enrichment, color=colors[space],
                              linestyle='-' if exclusion == 0 else '--', marker='o', markersize=4,
                              label=f'{SPACES[space]}, exclude ±{exclusion}')
            axis.axhline(1, color='black', linewidth=.8, alpha=.6)
            axis.set(title=title if row == 0 else '', xlabel='Number of neighbors',
                     ylabel=('All trials' if row == 0 else 'Held-out queries') + '\nAgreement / chance')
            axis.set_xticks(sorted(data.neighbors.unique()))
            axis.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False)
    similarity_note = 'reward counts within ±1; other labels exact' if 'past10_reward_count' in targets else 'exact label agreement'
    fig.suptitle(f'Neighborhood-size sensitivity · {similarity_note}\n'
                 'UMAP held-out queries remain descriptive: the projection was fit on all points', fontsize=14)
    fig.savefig(output / 'neighbor_count_sensitivity.png', dpi=180, facecolor='white')
    plt.close(fig)
