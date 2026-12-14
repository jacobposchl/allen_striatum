"""Neuron-level usage maps and matched group profiles."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


CELL_COLORS = {'D1': '#e69f00', 'D2': '#2878b5', 'Unlabeled': '#b5b5b5'}
REGION_COLORS = {'CP': '#8058a5', 'ACB': '#2d9276'}
ANIMAL_COLORS = ['#445f7c', '#ab7451', '#738d5b', '#a06c92']


def draw(output, source, mode='full'):
    output, source = Path(output), Path(source)
    prefix = '' if mode == 'full' else 'masked_'
    units = pd.read_csv(output/(prefix+'neuron_summary.csv'))
    usage = pd.read_csv(output/(prefix+'unit_kernel_usage.csv'))
    tests = pd.read_csv(output/'kernel_group_tests.csv')
    global_tests = pd.read_csv(output/'global_group_tests.csv')
    animals = pd.read_csv(output/'animal_kernel_contrasts.csv')
    if 'mode' in tests:
        tests = tests[tests['mode'] == mode]
        global_tests = global_tests[global_tests['mode'] == mode]
        animals = animals[animals['mode'] == mode]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white'})
    matrix = usage.pivot(index='unit_index', columns='kernel', values='usage_share')
    ordered = units.assign(region_order=units.ccf_acronym.map({'CP': 0, 'ACB': 1})).sort_values(
        ['region_order', 'dominant_kernel', 'dominant_share'], ascending=[True, True, False])
    ordered[['unit_index', 'global_unit_id', 'ccf_acronym', 'label', 'animal']].to_csv(
        output/(prefix+'heatmap_neuron_order.csv'), index=False)
    fig = plt.figure(figsize=(10, 7), layout='constrained')
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 7], width_ratios=[.22, .22, 8, .28])
    ax = fig.add_subplot(grid[0, 2])
    average = matrix.mean()*100
    ax.bar(np.arange(len(average)), average, color='#577f9d', width=.7)
    ax.set(ylabel='Mean\nusage (%)', xticks=[], xlim=(-.5, len(average)-.5),
           title='Kernel usage by neuron' if mode == 'full' else 'Kernel usage at hidden time bins')
    ax.grid(axis='y', alpha=.15)
    cell_ax, animal_ax = [fig.add_subplot(grid[1, i]) for i in range(2)]
    cell_codes = ordered.label.map({name: i for i, name in enumerate(CELL_COLORS)})
    cell_ax.imshow(cell_codes.to_numpy()[:, None], aspect='auto', interpolation='nearest',
                   cmap=ListedColormap(list(CELL_COLORS.values())), vmin=0, vmax=2)
    animal_ids = sorted(units.animal.unique())
    animal_codes = ordered.animal.map({name: i for i, name in enumerate(animal_ids)})
    animal_ax.imshow(animal_codes.to_numpy()[:, None], aspect='auto', interpolation='nearest',
                     cmap=ListedColormap(ANIMAL_COLORS), vmin=0, vmax=3)
    for axis, title in [(cell_ax, 'Type'), (animal_ax, 'Animal')]:
        axis.set(xticks=[], yticks=[])
        axis.set_title(title, fontsize=7, y=1.005)
        axis.spines[:].set_visible(False)
    ax = fig.add_subplot(grid[1, 2])
    values = matrix.loc[ordered.unit_index].to_numpy()*100
    limit = max(10, np.ceil(np.nanquantile(values, .995)/5)*5)
    color = plt.get_cmap('magma').copy()
    color.set_bad('#dddddd')
    im = ax.imshow(values, aspect='auto', interpolation='nearest', cmap=color, vmin=0, vmax=limit)
    cp = ordered.ccf_acronym.eq('CP').sum()
    ax.axhline(cp-.5, color='white', lw=1.2)
    ax.set(xticks=np.arange(matrix.shape[1]), xticklabels=matrix.columns,
           yticks=[(cp-1)/2, (cp+len(units)-1)/2],
           yticklabels=[f'CP\n{cp} units', f'ACB\n{len(units)-cp} units'], xlabel='Kernel')
    ax.tick_params(axis='both', length=0)
    cax = fig.add_subplot(grid[1, 3])
    fig.colorbar(im, cax=cax, label='Within-neuron usage (%)', extend='max')
    handles = [Line2D([], [], marker='s', color=color, ls='', label='Untagged' if name == 'Unlabeled' else name)
               for name, color in CELL_COLORS.items()]
    handles += [Line2D([], [], marker='s', color=color, ls='', label=str(animal))
                for animal, color in zip(animal_ids, ANIMAL_COLORS)]
    fig.legend(handles=handles, loc='outside upper center', frameon=False, ncol=7, fontsize=8)
    fig.savefig(output/(prefix+'neuron_kernel_usage.png'), dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True, layout='constrained')
    for column, comparison in enumerate(['CP minus ACB', 'D1 minus D2']):
        positive, negative = comparison.split(' minus ')
        colors = REGION_COLORS if column == 0 else CELL_COLORS
        for row, control in enumerate(['primary', 'rate matched']):
            ax = axes[row, column]
            part = tests[(tests.comparison == comparison) & (tests.control == control)].sort_values('kernel')
            global_p = global_tests[(global_tests.comparison == comparison) &
                                   (global_tests.control == control)].holm_p.iloc[0]
            for name, field in [(positive, 'positive_share_pct'), (negative, 'negative_share_pct')]:
                ax.plot(part.kernel, part[field], 'o-', color=colors[name], label=name, lw=1.4, ms=4)
            significant = part[part.fdr_q < .05]
            top = part[['positive_share_pct', 'negative_share_pct']].to_numpy().max()
            if len(significant):
                star_y = significant[['positive_share_pct', 'negative_share_pct']].max(axis=1)+.05*top
                ax.scatter(significant.kernel, star_y, marker='*', color='#333333', s=28,
                           label='FDR < .05')
            prefix = 'Matched' if control == 'primary' else '+ firing-rate matching'
            p_label = '< .001' if global_p < .001 else f'= {global_p:.3f}'
            ax.set(title=f'{positive} vs {negative} · {prefix}\nGlobal adjusted p {p_label}',
                   ylabel='Mean kernel usage (%)', xticks=np.arange(1, matrix.shape[1]+1),
                   ylim=(0, top*1.16))
            ax.grid(axis='y', alpha=.15)
            ax.legend(frameon=False, fontsize=8, ncol=3)
            if row == 1:
                ax.set_xlabel('Kernel')
    fig.savefig(output/(prefix+'anatomy_cell_type_profiles.png'), dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    for ax, comparison in zip(axes, ['CP minus ACB', 'D1 minus D2']):
        part = animals[(animals.comparison == comparison) & (animals.control == 'rate matched')]
        ax.axhline(0, color='.55', lw=.8)
        for i, (animal, group) in enumerate(part.groupby('animal')):
            group = group.sort_values('kernel')
            ax.plot(group.kernel, group.difference_pp, 'o-', color=ANIMAL_COLORS[i], lw=.9,
                    ms=3, alpha=.8, label=str(animal))
        mean = tests[(tests.comparison == comparison) & (tests.control == 'rate matched')]
        ax.plot(mean.kernel, mean.difference_pp, 'o-', color='#222222', lw=2, ms=4, label='Mean')
        ax.set(title=comparison+' · rate matched', xlabel='Kernel', ylabel='Usage difference (percentage points)',
               xticks=np.arange(1, matrix.shape[1]+1))
        ax.grid(axis='y', alpha=.15)
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(output/(prefix+'animal_usage_contrasts.png'), dpi=190)
    plt.close(fig)

    if mode == 'full':
        all_tests = pd.read_csv(output/'kernel_group_tests.csv')
        eligible = all_tests[(all_tests.comparison == 'CP minus ACB') &
                             (all_tests.control == 'rate matched') & (all_tests.fdr_q < .05)]
        repeated = eligible.groupby('kernel')['mode'].nunique()
        selected = repeated[repeated == 2].index.to_list()
        if not selected:
            return
        kernels = pd.read_csv(source/'kernels.csv')
        fig, axes = plt.subplots(2, len(selected), figsize=(3.1*len(selected), 4.6),
                                  squeeze=False, layout='constrained')
        for column, kernel in enumerate(selected):
            ax = axes[0, column]
            ax.axhline(0, color='.7', lw=.7)
            ax.plot(kernels.lag_s, kernels[f'kernel_{kernel}'], color='#26836c', lw=1.8)
            ax.set(title=f'Kernel {kernel}', xlabel='Lag (s)', ylabel='Kernel weight')
            ax.grid(axis='y', alpha=.15)
            ax = axes[1, column]
            part = animals[(animals.comparison == 'CP minus ACB') &
                           (animals.control == 'rate matched') & (animals.kernel == kernel)]
            for row in part.itertuples():
                ax.plot([0, 1], [row.positive_share_pct, row.negative_share_pct],
                        'o-', color='#aaaaaa', alpha=.8, ms=3, lw=.8)
            mean = tests[(tests.comparison == 'CP minus ACB') &
                         (tests.control == 'rate matched') & (tests.kernel == kernel)].iloc[0]
            ax.scatter([0, 1], [mean.positive_share_pct, mean.negative_share_pct],
                       c=[REGION_COLORS['CP'], REGION_COLORS['ACB']], s=70, zorder=4)
            ax.set(xticks=[0, 1], xticklabels=['CP', 'ACB'], xlim=(-.3, 1.3),
                   ylabel='Kernel usage (%)', title=f'FDR q = {mean.fdr_q:.3f}')
            ax.grid(axis='y', alpha=.15)
        fig.savefig(output/'regional_kernel_effects.png', dpi=190)
        plt.close(fig)
