"""Cue-centered trial maps, probe comparisons, and held-out confusion matrices."""
import numpy as np
import pandas as pd

from src.experiments.forecasting.cue_trial import TARGET_LABELS


def plot_results(table, scores, confusions, output, info):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    titles = dict(choice='Left versus right', reward='Rewarded versus unrewarded', choice_reward='Choice × reward: four labels')
    palettes = dict(choice=['#246db4', '#e07b27'], reward=['#a74f95', '#248c69'],
                    choice_reward=['#246db4', '#81b9e2', '#e07b27', '#efbd86'])
    date = pd.Timestamp(info['session'][:10]).strftime('%B %d')
    points = table.iloc[np.random.default_rng(0).permutation(len(table))]

    def draw_map(axis, target):
        labels = TARGET_LABELS[target]
        axis.scatter(points.umap_1, points.umap_2, c=np.asarray(palettes[target])[points[target].to_numpy(int)],
                     s=22, alpha=.85, linewidths=.2, edgecolors='white')
        axis.set_title(titles[target], fontsize=14, pad=12)
        axis.set(xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal')
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        handles = [Line2D([], [], marker='o', linestyle='', markersize=6, color=color,
                          label=f'{label} ({table[target].eq(i).sum()})')
                   for i, (color, label) in enumerate(zip(palettes[target], labels))]
        axis.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.04),
                    frameon=False, ncol=2, fontsize=9)

    fig, axes = plt.subplots(1, 3, figsize=(17, 7))
    fig.subplots_adjust(left=.035, right=.99, top=.83, bottom=.24, wspace=.2)
    for axis, target in zip(axes, TARGET_LABELS):
        draw_map(axis, target)
    fig.suptitle(f'{date} · one point per trial · −1 to +1 s around cue', fontsize=19, y=.96)
    fig.text(.5, .045, f'{len(table)} trials · 64D representation: 32D pre-cue state + 32D post-cue state\n'
             'One label-free UMAP shared across all three panels; includes encoder-training trials.\n'
             'Decoding is evaluated separately on held-out trials in the original 64D space.',
             ha='center', fontsize=10, color='#454b52', linespacing=1.6)
    fig.savefig(output / 'cue_trial_umap_panels.png', dpi=200, facecolor='white')
    plt.close(fig)
    for target in TARGET_LABELS:
        fig, axis = plt.subplots(figsize=(8, 8))
        fig.subplots_adjust(left=.08, right=.95, top=.85, bottom=.22)
        draw_map(axis, target)
        fig.suptitle(f'{date} · one point per cue-centered trial', fontsize=16, y=.96)
        fig.text(.5, .025, f'{len(table)} trials; −1 to +1 s around cue.\n'
                 'Concatenated pre/post dynamic states; same UMAP coordinates across labelings.', ha='center', fontsize=10)
        fig.savefig(output / f'cue_trial_umap_{target}.png', dpi=200, facecolor='white')
        plt.close(fig)

    names = ['dynamic', 'untrained_dynamic', 'time_and_history']
    colors = ['#186e9c', '#929aa3', '#755799']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True, constrained_layout=True)
    for axis, target in zip(axes, TARGET_LABELS):
        selected = scores.loc[scores.target.eq(target)].set_index('representation').loc[names]
        heights = selected.balanced_accuracy.to_numpy()
        axis.bar(range(3), heights, color=colors, width=.65)
        # CI lines are drawn separately: percentile intervals need not enclose the point estimate.
        for x, row in enumerate(selected.itertuples()):
            axis.plot([x, x], [row.balanced_accuracy_ci_low, row.balanced_accuracy_ci_high], color='black', linewidth=1.2)
            axis.plot([x-.06, x+.06], [row.balanced_accuracy_ci_low]*2, color='black', linewidth=1.2)
            axis.plot([x-.06, x+.06], [row.balanced_accuracy_ci_high]*2, color='black', linewidth=1.2)
            axis.text(x, row.balanced_accuracy + .015, f'{row.balanced_accuracy:.1%}', ha='center', fontsize=10)
        axis.axhline(1 / len(TARGET_LABELS[target]), color='black', linestyle='--', linewidth=1)
        axis.set_xticks(range(3), ['Trained\ndynamics', 'Untrained\ndynamics', 'Time +\nhistory'])
        axis.set(title=titles[target], ylim=(0, 1.1))
    axes[0].set_ylabel('Test balanced accuracy')
    fig.suptitle(f'Linear probes · {int(scores.fit_trials.iloc[0])} fit trials / {int(scores.test_trials.iloc[0])} test trials\n'
                 '95% intervals resample held-out temporal segments; dashed lines = balanced chance', fontsize=13)
    fig.savefig(output / 'linear_probe_scores.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3), constrained_layout=True)
    for axis, target in zip(axes, TARGET_LABELS):
        labels = TARGET_LABELS[target]
        group = confusions.loc[confusions.target.eq(target) & confusions.representation.eq('dynamic')]
        fractions = group.pivot(index='actual', columns='predicted', values='fraction').loc[labels, labels]
        counts = group.pivot(index='actual', columns='predicted', values='count').loc[labels, labels]
        im = axis.imshow(fractions, vmin=0, vmax=1, cmap='Blues')
        short = [name.replace(' ', '\n') for name in labels]
        axis.set_xticks(range(len(labels)), short, fontsize=9)
        axis.set_yticks(range(len(labels)), short, fontsize=9)
        axis.set(xlabel='Predicted', ylabel='Actual', title=titles[target])
        for i in range(len(labels)):
            for j in range(len(labels)):
                axis.text(j, i, f'{counts.iloc[i,j]}\n{fractions.iloc[i,j]:.0%}', ha='center', va='center',
                          color='white' if fractions.iloc[i,j] > .5 else 'black', fontsize=10)
    fig.colorbar(im, ax=axes, shrink=.7, label='Fraction within actual class')
    fig.suptitle('Trained dynamic states · held-out trial confusion matrices', fontsize=15)
    fig.savefig(output / 'linear_probe_confusions.png', dpi=180, facecolor='white')
    plt.close(fig)
