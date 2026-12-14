"""Compact functional-profile summaries and observed response-shape examples."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.experiments.responses.dunl_shape_behavior_model import GROUPS


COLORS = dict(Response='#9063ac', Choice='#527caa', Outcome='#ba7a39',
              Latency='#479a91', Licking='#a95571', **{'Shared behavior': '#8a8a8a',
              'Unresolved': '#c7c7c7', 'Insufficient trials': '#efefef'})
NAMES = dict(Response='Response / no response', Choice='Left / right choice',
             Outcome='Reward / omission', Latency='Response latency', Licking='Licking',
             **{'All behavior': 'All behavior'})


def examples(summary, tests, data, shapes, times, output):
    selected = []
    for factor in GROUPS:
        candidates = tests[(tests.factor == factor) & tests.validated_association].sort_values('cv_gain', ascending=False)
        if len(candidates):
            selected.append((factor, candidates.iloc[0]))
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 2, figsize=(10, 2.45*len(selected)),
                              squeeze=False, layout='constrained')
    metadata = summary.set_index('unit_index')
    for row, (factor, result) in enumerate(selected):
        uid = int(result.unit_index)
        group = data[data.unit_index.eq(uid) & data.eligible].copy()
        if factor in ['Choice', 'Outcome', 'Latency']:
            group = group[group.condition.ne('No response')]
        if factor == 'Response':
            values, names = group.no_response.to_numpy(), ['Response', 'No response']
        elif factor == 'Choice':
            values, names = group.right_choice.to_numpy(), ['Left', 'Right']
        elif factor == 'Outcome':
            values, names = group.reward.to_numpy(), ['Omission', 'Reward']
        elif factor == 'Latency':
            values, names = group.reaction_time_s.to_numpy(), ['Faster half', 'Slower half']
        else:
            values, names = group.lick_centroid_s.to_numpy(), ['Earlier licking', 'Later licking']
        y = shapes[group.cache_row.to_numpy()]*np.sqrt(len(times))
        order = np.argsort(values, kind='stable')
        high = values > .5 if factor in ['Response', 'Choice', 'Outcome'] else values > np.median(values)
        ax = axes[row, 0]
        ax.imshow(y[order], extent=[-.5, 5, len(y)+.5, .5], aspect='auto',
                  interpolation='nearest', cmap='RdBu_r', vmin=-3, vmax=3)
        ax.axvline(0, color='.4', ls=':', lw=.8)
        ax.axhline((~high).sum()+.5, color='.35', lw=.6)
        ax.set_ylabel('Trials sorted by '+('lick timing' if factor == 'Licking' else factor.lower()))
        unit = metadata.loc[uid]
        label = unit.label.replace('Unlabeled', 'Untagged')
        ax.set_title(f'#{uid} · {label} · {unit.ccf_acronym}', fontsize=10)
        ax = axes[row, 1]
        for mask, name, color in [(~high, names[0], '#536a85'), (high, names[1], '#c47d38')]:
            ax.plot(times, y[mask].mean(axis=0), color=color, lw=1.7, label=f'{name} (n={mask.sum()})')
        ax.axvline(0, color='.5', ls=':', lw=.8)
        ax.axhline(0, color='.8', lw=.6)
        ax.set(ylabel='Mean normalized shape', xlim=(-.5, 5))
        ax.set_title(f'{NAMES[factor]} · unique CV gain {100*result.cv_gain:.1f} pp · q={result.q:.3g}', fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
        for ax in axes[row]:
            ax.set_xticks([0, 1, 2, 3, 4, 5])
            if row == len(selected)-1:
                ax.set_xlabel('Time from go cue (s)')
    fig.savefig(output/'behavior_shape_examples.png', dpi=190, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def draw(summary, tests, factors, data, shapes, times, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    individual = factors[factors.factor.ne('All behavior')].iloc[::-1]
    ax = axes[0]
    ax.barh(np.arange(len(individual)), individual.validated,
            color=[COLORS[f] for f in individual.factor])
    ax.set(yticks=np.arange(len(individual)), yticklabels=[NAMES[f] for f in individual.factor],
           xlabel='Neurons with FDR support + predictive association', title='What explains shape changes?')
    for i, r in enumerate(individual.itertuples()):
        ax.text(r.validated+2, i, f'{r.validated} / {r.tested}', va='center', fontsize=9)
    ax.set_xlim(0, max(individual.validated.max()*1.32, 15))
    ax.grid(axis='x', alpha=.15)
    ax = axes[1]
    for name, color in COLORS.items():
        part = summary[summary.dominant_association.eq(name)]
        if part.cv_full_r2.notna().any():
            ax.scatter(100*part.cv_time_gain, 100*part.cv_behavior_gain, s=13,
                       color=color, linewidths=0, alpha=.7, label=f'{name} ({len(part)})')
    ax.axhline(0, color='.6', lw=.8)
    ax.axvline(0, color='.6', lw=.8)
    ax.set(xlabel='CV gain from session progression (pp)', ylabel='Additional CV gain from behavior (pp)',
           title='Behavior versus gradual session changes')
    ax.legend(frameon=False, fontsize=8, loc='best')
    ax.grid(alpha=.12)
    fig.savefig(output/'behavior_associations.png', dpi=210, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)

    ordered = summary[summary.cv_full_r2.notna()].copy()
    ordered['group_order'] = ordered.dominant_association.map({name: i for i, name in enumerate(COLORS)})
    ordered = ordered.sort_values(['group_order', 'cv_behavior_gain'], ascending=[True, False])
    values = tests.pivot(index='unit_index', columns='factor', values='cv_gain').reindex(
        index=ordered.unit_index, columns=list(GROUPS))
    supported = tests.pivot(index='unit_index', columns='factor', values='supported').reindex(
        index=ordered.unit_index, columns=list(GROUPS)).eq(True)
    values = 100*values.where(supported)
    vmax = max(2, np.nanpercentile(abs(values.to_numpy()), 98))
    fig, ax = plt.subplots(figsize=(7.4, 7), layout='constrained')
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#dedede')
    im = ax.imshow(values, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax,
                   interpolation='nearest')
    centers, labels = [], []
    start = 0
    for name, group in ordered.groupby('dominant_association', sort=False):
        end = start+len(group)
        centers.append((start+end-1)/2)
        labels.append(f'{name} · {len(group)}')
        if start:
            ax.axhline(start-.5, color='white', lw=1)
        start = end
    ax.set(yticks=centers, yticklabels=labels, xticks=np.arange(len(GROUPS)),
           xticklabels=list(GROUPS), title='Neuron profiles · one row per neuron')
    fig.colorbar(im, ax=ax, label='Unique held-out gain (percentage points)', shrink=.8, extend='both')
    fig.savefig(output/'neuron_behavior_profiles.png', dpi=210, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)
    examples(summary, tests, data, shapes, times, output)
