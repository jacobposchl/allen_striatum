"""Descriptive activity of tested units; functional selections are not independent."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf


GROUPS = {'pre_action': 'Action', 'pre_value': 'Chosen value',
          'post_outcome': 'Outcome', 'post_expectation': 'Expectation'}
COLORS = {'CP': '#7669ad', 'ACB': '#27896b', 'D1': '#c77936',
          'D2': '#4081b4', 'Unlabeled': '#969faa'}
SPLITS = [('region', ['CP', 'ACB']), ('label', ['D1', 'D2', 'Unlabeled'])]


def extract_activity(output):
    cfg = OmegaConf.load(output / 'config.yaml')
    tests = pd.read_csv(output / 'neuron_tests.csv')
    tests = tests.loc[tests.test.isin(GROUPS)]
    if tests.duplicated(['global_unit_id', 'test']).any():
        raise ValueError('Duplicate unit/test assignments')
    positive = tests.pivot(index='global_unit_id', columns='test', values='supported')
    if positive.isna().any().any():
        raise ValueError('Encoding tests have inconsistent unit inventories')
    rates, curves = [], []
    baseline_duration = float(cfg.baseline_from_cue_s[1] - cfg.baseline_from_cue_s[0])
    for folder in sorted((output / 'cache').iterdir()):
        if not folder.is_dir():
            continue
        units = pd.read_csv(folder / 'units.csv')
        trials = pd.read_csv(folder / 'trials.csv')
        trials = trials.loc[trials.neural_eligible].reset_index(drop=True)
        with np.load(folder / 'responses.npz') as arrays:
            np.testing.assert_array_equal(units.id, arrays['unit_id'])
            np.testing.assert_array_equal(trials.stored_trial_index, arrays['stored_trial_index'])
            keep = units.global_unit_id.isin(positive.index).to_numpy()
            units = units.loc[keep].reset_index(drop=True)
            if not len(units):
                continue
            pre = arrays['pre_counts'][:, keep] / float(cfg.bin_size_s)
            post = arrays['post_counts'][:, keep] / float(cfg.bin_size_s)
            baseline = arrays['baseline_counts'][:, keep] / baseline_duration
            times = {'pre': arrays['pre_centers'], 'post': arrays['post_centers']}
        raw = np.concatenate([pre, post], axis=2).mean(axis=(0, 2))
        np.testing.assert_allclose(raw, units.mean_analysis_rate_hz)
        for index, unit in enumerate(units.itertuples()):
            row = dict(global_unit_id=unit.global_unit_id, session=folder.name,
                       region=unit.ccf_acronym, label=unit.label, sorting=unit.decoder_label,
                       rate_hz=raw[index], baseline_rate_hz=baseline[:, index].mean())
            row.update(positive.loc[unit.global_unit_id].to_dict())
            rates.append(row)
        pre_delta, post_delta = pre - baseline[:, :, None], post - baseline[:, :, None]
        conditions = {
            'all_tested': [('Omission', trials.rewarded.eq(0)), ('Reward', trials.rewarded.eq(1))],
            'pre_action': [('Left', trials.animal_response.eq(0)), ('Right', trials.animal_response.eq(1))],
            'post_outcome': [('Omission', trials.rewarded.eq(0)), ('Reward', trials.rewarded.eq(1))],
        }
        for group in ['pre_value', 'post_expectation']:
            strata = ['animal_response'] if group == 'pre_value' else ['animal_response', 'rewarded']
            median = trials.groupby(strata).q_chosen.transform('median')
            conditions[group] = [('Low Q', trials.q_chosen.le(median)),
                                 ('High Q', trials.q_chosen.gt(median))]
        for group, masks in conditions.items():
            epochs = ['pre', 'post'] if group == 'all_tested' else [
                'pre' if group.startswith('pre_') else 'post']
            for condition, mask in masks:
                if not mask.any():
                    continue
                for epoch in epochs:
                    delta = pre_delta if epoch == 'pre' else post_delta
                    mean = delta[mask].mean(axis=0)
                    for index, unit in enumerate(units.itertuples()):
                        if group != 'all_tested' and not positive.loc[unit.global_unit_id, group]:
                            continue
                        curves.extend(dict(global_unit_id=unit.global_unit_id, session=folder.name,
                                           region=unit.ccf_acronym, label=unit.label, group=group,
                                           condition=condition, epoch=epoch, time_s=float(time),
                                           delta_hz=float(value), trials=int(mask.sum()))
                                      for time, value in zip(times[epoch], mean[index]))
    rates, curves = pd.DataFrame(rates), pd.DataFrame(curves)
    assert len(rates) == len(positive) and rates.global_unit_id.is_unique
    assert set(rates.sorting).issubset({'sua', 'mua'})
    rates.to_csv(output / 'unit_firing_rates.csv', index=False)
    curves.to_csv(output / 'unit_group_response_curves.csv', index=False)
    return rates, curves


def response_panel(ax, data, field, categories, conditions):
    handles = []
    for category in categories:
        part = data.loc[data[field].eq(category)]
        count = part.global_unit_id.nunique()
        if not count:
            continue
        handles.append(Line2D([0], [0], color=COLORS[category], lw=2,
                              label=f'{category} (n={count})'))
        for condition, style in zip(conditions, ['-', '--']):
            for _, epoch in part.loc[part.condition.eq(condition)].groupby('epoch'):
                curve = epoch.groupby('time_s').delta_hz.mean()
                ax.plot(curve.index, curve.values, color=COLORS[category], ls=style, lw=2)
    ax.axhline(0, color='#bbbbbb', lw=.8)
    ax.set_ylabel('Change from baseline (spikes/s)')
    ax.legend(handles=handles, frameon=False, fontsize=9, loc='best')
    ax.grid(axis='y', alpha=.15)


def plot_responses(output, curves):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout='constrained')
    for ax, (field, categories), title in zip(axes, SPLITS, ['Region', 'Recorded cell label']):
        response_panel(ax, curves.loc[curves.group.eq('all_tested')], field, categories,
                       ['Omission', 'Reward'])
        ax.set(title=title, xlabel='Time from choice / outcome (s)')
        ax.axvline(0, color='#999999', lw=.8, ls=':')
    fig.suptitle('All tested units · reward dashed, omission solid', fontsize=14)
    fig.savefig(output / 'response_activity_by_type.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(12, 13), sharey='row', layout='constrained')
    for row, (group, name) in enumerate(GROUPS.items()):
        data = curves.loc[curves.group.eq(group)]
        conditions = (['Left', 'Right'] if group == 'pre_action' else
                      ['Omission', 'Reward'] if group == 'post_outcome' else ['Low Q', 'High Q'])
        for ax, (field, categories) in zip(axes[row], SPLITS):
            response_panel(ax, data, field, categories, conditions)
            ax.set_title(f'{name} · {conditions[0]} solid, {conditions[1]} dashed', fontsize=12)
            ax.set_xlabel('Time before choice (s)' if group.startswith('pre_') else 'Time after outcome (s)')
    fig.suptitle('Positive response groups: region (left) and cell label (right)', fontsize=15)
    fig.savefig(output / 'response_activity_by_function.png', dpi=180)
    plt.close(fig)


def plot_rates(output, rates):
    panels = [('Region', [(name, rates.loc[rates.region.eq(name)]) for name in ['CP', 'ACB']]),
              ('Recorded cell label', [(name, rates.loc[rates.label.eq(name)])
                                       for name in ['D1', 'D2', 'Unlabeled']]),
              ('Response group', [(name, rates.loc[rates[group]]) for group, name in GROUPS.items()] +
               [('No positive test', rates.loc[~rates[list(GROUPS)].any(axis=1)])])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharex=True, layout='constrained',
                             gridspec_kw={'width_ratios': [1, 1, 1.3]})
    rng = np.random.default_rng(42)
    summaries = []
    for ax, (title, groups) in zip(axes, panels):
        for y, (name, frame) in enumerate(groups):
            color = COLORS.get(name, '#677e9b')
            for sorting, marker in [('sua', 'o'), ('mua', '^')]:
                part = frame.loc[frame.sorting.eq(sorting)]
                jitter = rng.uniform(-.18, .18, len(part)) if len(frame) > 1 else np.zeros(len(part))
                ax.scatter(part.rate_hz, y + jitter,
                           marker=marker, s=40 if len(frame) < 4 else 14,
                           color=color, alpha=1 if len(frame) < 4 else .35, linewidths=0)
            if len(frame):
                low, median, high = frame.rate_hz.quantile([.25, .5, .75])
                if len(frame) >= 4:
                    ax.plot([low, high], [y, y], color='#20252c', lw=4, solid_capstyle='round')
                    ax.plot(median, y, '|', color='white', ms=10, mew=2)
                summaries.append(dict(grouping=title, group=name, units=len(frame),
                                      median_hz=median, q25_hz=low, q75_hz=high,
                                      sua=int(frame.sorting.eq('sua').sum()),
                                      mua=int(frame.sorting.eq('mua').sum())))
        ax.set(yticks=range(len(groups)), yticklabels=[f'{name} (n={len(frame)})' for name, frame in groups],
               title=title, xlabel='Mean firing rate (spikes/s)', xscale='log',
               ylim=(len(groups) - .5, -.5))
        ax.grid(axis='x', alpha=.15)
        ax.tick_params(axis='y', length=0)
    handles = [Line2D([0], [0], color='#677e9b', marker=marker, ls='', label=label)
               for marker, label in [('o', 'SUA'), ('^', 'MUA')]]
    axes[0].legend(handles=handles, frameon=False, loc='lower right')
    fig.suptitle('Firing-rate distributions · each point is one unit', fontsize=15)
    fig.savefig(output / 'firing_rate_distributions.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(output / 'firing_rate_group_summary.csv', index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


def run(output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    rates, curves = extract_activity(output)
    plot_responses(output, curves)
    plot_rates(output, rates)
    print(f'Saved activity and rate figures for {len(rates)} units to {output}')
