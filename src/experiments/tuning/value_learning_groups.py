"""Describe existing positive neural tests by region and recorded cell label."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf


TESTS = {
    'pre_action': 'Pre-choice action',
    'pre_value': 'Pre-choice chosen value',
    'post_outcome': 'Post-outcome reward',
    'post_expectation': 'Post-outcome expectation',
    'next_choice': 'Next-choice prediction',
}


def plot_groups(output):
    output = Path(output)
    cfg = OmegaConf.load(output / 'config.yaml')
    tests = pd.read_csv(output / 'neuron_tests.csv')
    metadata = pd.concat([
        pd.read_csv(path)[['global_unit_id', 'label', 'ccf_acronym']]
        for path in sorted((output / 'cache').glob('*/units.csv'))
    ], ignore_index=True)
    tests = tests.loc[tests.test.isin(TESTS)].merge(
        metadata, on='global_unit_id', how='left', validate='many_to_one')
    if tests.label.isna().any() or not tests.region.eq(tests.ccf_acronym).all():
        raise ValueError('Missing or inconsistent unit metadata')
    if not set(tests.label).issubset({'D1', 'D2', 'Unlabeled'}):
        raise ValueError('Unexpected cell labels')
    if tests.duplicated(['global_unit_id', 'test']).any():
        raise ValueError('Repeated unit/test rows')
    expected = tests.q_value.lt(.05) & tests.cv_gain.gt(0)
    if not expected.eq(tests.supported).all():
        raise ValueError('Positive flags disagree with existing analysis definition')
    tests['region_label'] = tests.region + ' / ' + tests.label
    groups = [
        ('region', ['CP', 'ACB'], 'Region'),
        ('label', ['D1', 'D2', 'Unlabeled'], 'Recorded cell label'),
        ('region_label', [f'{region} / {label}' for region in ['CP', 'ACB']
                          for label in ['D1', 'D2', 'Unlabeled']], 'Region × recorded cell label'),
    ]
    rows = []
    for field, categories, _ in groups:
        for category in categories:
            for test in TESTS:
                part = tests.loc[tests[field].eq(category) & tests.test.eq(test) & tests.p_value.notna()]
                count, positive = len(part), int(part.supported.sum())
                rows.append(dict(grouping=field, group=category, test=test,
                                 tested=count, positive=positive,
                                 percent_positive=100 * positive / count if count else np.nan,
                                 sessions=part.session.nunique()))
    summary = pd.DataFrame(rows)
    summary.to_csv(output / 'neuron_group_summary.csv', index=False)
    tests.loc[tests.supported, ['global_unit_id', 'session', 'unit_id', 'region',
                               'label', 'test', 'q_value', 'cv_gain']].to_csv(
        output / 'positive_neurons_by_group.csv', index=False)

    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True, layout='constrained')
    shown_tests = ['pre_action', 'pre_value', 'post_outcome', 'post_expectation']
    pre_label = 'before go cue' if cfg.get('pre_anchor') == 'go_cue' else 'before choice'
    post_label = 'after choice lick' if cfg.get('post_anchor') == 'choice' else 'after outcome'
    labels = [f'Action\n({pre_label})', f'Chosen value\n({pre_label})',
              f'Reward vs omission\n({post_label})', f'Prior expectation\n({post_label})']
    positions = np.arange(len(shown_tests)) * 1.35
    colors = {'CP': '#7669ad', 'ACB': '#27896b', 'D1': '#c77936',
              'D2': '#4081b4', 'Unlabeled': '#a5adb8'}
    for ax, (field, categories, title) in zip(axes, groups[:2]):
        part = summary.loc[summary.grouping.eq(field)]
        height = .22
        offsets = (np.arange(len(categories)) - (len(categories) - 1) / 2) * .27
        for category, offset in zip(categories, offsets):
            rows = part.loc[part.group.eq(category)].set_index('test').reindex(shown_tests)
            bars = ax.barh(positions + offset, rows.percent_positive, height=height,
                           color=colors[category], label=category)
            for bar, row in zip(bars, rows.itertuples()):
                ax.text(bar.get_width() + .25, bar.get_y() + height / 2,
                        f'{row.positive}/{row.tested}', va='center', fontsize=10,
                        color='#303640')
        maximum = summary.loc[summary.grouping.isin(['region', 'label']) &
                              summary.test.isin(shown_tests), 'percent_positive'].max()
        tick_step = 1 if maximum <= 5 else 5
        tick_max = max(2*tick_step, tick_step * np.ceil(maximum / tick_step))
        ax.set(title=title, xlabel='Positive units (%)', xlim=(0, tick_max * 1.15),
               xticks=np.arange(0, tick_max + tick_step, tick_step), yticks=positions, yticklabels=labels)
        ax.set_ylim(positions[-1] + .65, -.8)
        ax.tick_params(axis='y', length=0, pad=10)
        ax.grid(axis='x', color='#e8ebef', linewidth=.8)
        ax.set_axisbelow(True)
        ax.legend(loc='upper left', bbox_to_anchor=(0, 1.01), ncol=len(categories),
                  frameon=False, fontsize=10, handlelength=1.2, columnspacing=1.2)
        ax.set_title(title, pad=38, fontsize=15, weight='bold')
    fig.savefig(output / 'neuron_group_distribution.png', dpi=200)
    plt.close(fig)
    print(summary.loc[summary.grouping.ne('region_label')].to_string(index=False))
    print(f'Saved {output / "neuron_group_distribution.png"}')
