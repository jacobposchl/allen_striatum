"""Pathway composition, within-pathway prevalence, and recording-matched effects."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


COLORS = {'D1': '#d17b31', 'D2': '#347eb8', 'Unlabeled': '#999999'}


def plot_results(table, counts, results, cdfs, binary, continuous, output):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3), sharey=True, layout='constrained',
                             gridspec_kw={'width_ratios': [1.4, 1, 1.2]})
    names = list(binary)
    primary = results[results.matching.eq('recording_region')].set_index('feature')
    for i, name in enumerate(names):
        group = counts[counts.feature.eq(name)].set_index('label')
        for j, label in enumerate(COLORS):
            r = group.loc[label]
            axes[0].text(j, i, f'{int(r.positive)}/{int(r.eligible)}', color=COLORS[label],
                         ha='center', va='center', fontsize=10)
        for label, offset in [('D1', -.10), ('D2', .10)]:
            axes[1].scatter(100 * group.loc[label, 'fraction'], i + offset, color=COLORS[label], s=36, label=label if i == 0 else None)
        if name in primary.index:
            r = primary.loc[name]
            axes[2].errorbar(100 * r.effect, i, xerr=[[100 * (r.effect - r.ci_low)],
                                                    [100 * (r.ci_high - r.effect)]],
                            color='#454545', fmt='o', markersize=4, capsize=2)
        for ax in axes:
            ax.axhline(i + .5, color='.94', lw=.7, zorder=0)
    axes[0].set_yticks(range(len(names)), list(binary.values()))
    axes[0].set_ylim(len(names) - .5, -.65)
    axes[0].set_xlim(-.55, 2.55)
    axes[0].set_xticks(range(3), ['D1', 'D2', 'Untagged'])
    axes[0].xaxis.tick_top()
    for tick, label in zip(axes[0].get_xticklabels(), COLORS):
        tick.set_color(COLORS[label])
    axes[0].set_title('Group members / tested units', pad=25, fontsize=11)
    axes[0].spines[:].set_visible(False)
    axes[1].set_title('Fraction within each label', fontsize=11)
    axes[1].set_xlabel('Units in functional group (%)')
    axes[1].set_xlim(-2, 65)
    axes[1].legend(frameon=False, loc='lower right', fontsize=9)
    axes[2].set_title('Within recording + region', fontsize=11)
    axes[2].set_xlabel('D2 − D1 prevalence (percentage points)')
    axes[2].axvline(0, color='.65', ls='--', lw=1)
    for ax in axes:
        ax.tick_params(axis='y', length=0)
    for ax in axes[1:]:
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.grid(axis='x', color='.93')
        ax.set_axisbelow(True)
    fig.savefig(output / 'functional_group_pathways.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), layout='constrained')
    for ax, name in zip(axes, ['rise_preference', 'excess_variability']):
        data = cdfs[cdfs.matching.eq('recording_region') & cdfs.feature.eq(name)]
        for label in ['D1', 'D2']:
            ax.plot(data.x, data[f'{label.lower()}_cdf'], color=COLORS[label], label=label, lw=2)
        ax.set_xlabel(continuous[name])
        ax.set_ylabel('Matched cumulative fraction')
        ax.set_ylim(0, 1.02)
        ax.grid(color='.93')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(output / 'matched_pathway_distributions.png', dpi=180)
    plt.close(fig)
