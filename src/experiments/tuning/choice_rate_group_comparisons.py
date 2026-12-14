"""Matched group distributions, with equal recording/mouse weights and mouse sign flips."""
from itertools import product

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.experiments.tuning.choice_rate_plots import TERMS, load_validated_results


COMPARISONS = [
    ('hemisphere', 'hemisphere', 'Left', 'Right', 'animal'),
    ('cell_type', 'label', 'D1', 'D2', 'recording'),
    ('region', 'region', 'CP', 'ACB', 'recording'),
]


def matched_samples(data, field, first, second, match_level):
    """Retain both groups within recordings, or within mice for unilateral recordings."""
    relevant = data.loc[data[field].isin([first, second])]
    counts = pd.crosstab(relevant[match_level], relevant[field]).reindex(
        columns=[first, second], fill_value=0)
    matched = counts.index[(counts > 0).all(axis=1)]
    used = relevant.loc[relevant[match_level].isin(matched)].copy()
    support = []
    for recording, local in data.groupby('recording', sort=True):
        if local.animal.nunique() != 1:
            raise ValueError('A recording must belong to exactly one animal')
        key = local.animal.iloc[0] if match_level == 'animal' else recording
        support.append(dict(recording=recording, animal=local.animal.iloc[0],
                            group_a=first, group_b=second,
                            neurons_a=int(local[field].eq(first).sum()),
                            neurons_b=int(local[field].eq(second).sum()),
                            included=bool(key in matched), match_level=match_level))
    if used.animal.nunique() < 2:
        raise ValueError(f'At least two animals with both {first} and {second} are required')
    return used, pd.DataFrame(support)


def animal_distributions(data, field, first, second, value_field):
    """Each group CDF and mean averages recordings equally within a mouse."""
    values = data[value_field].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite values in {value_field}')
    grid = np.unique(values)
    grid = np.r_[np.nextafter(grid[0], -np.inf), grid]
    cdfs, means, support = [], [], []
    for animal, local in data.groupby('animal', sort=True):
        group_cdfs, group_means, counts = [], [], {}
        for suffix, group in [('a', first), ('b', second)]:
            subset = local.loc[local[field].eq(group)]
            recordings = [part[value_field].to_numpy(float)
                          for _, part in subset.groupby('recording', sort=True)]
            if not recordings:
                raise ValueError(f'Animal {animal} lacks group {group}')
            group_cdfs.append(np.mean([
                np.searchsorted(np.sort(part), grid, side='right') / len(part)
                for part in recordings], axis=0))
            group_means.append(np.mean([part.mean() for part in recordings]))
            counts[f'neurons_{suffix}'] = len(subset)
            counts[f'recordings_{suffix}'] = len(recordings)
        cdfs.append(group_cdfs)
        means.append(group_means)
        support.append(dict(animal=animal, **counts))
    return grid, np.array(cdfs), np.array(means), pd.DataFrame(support)


def animal_sign_flip(differences):
    """Enumerate whole-mouse sign flips; requires independent, null-symmetric contrasts."""
    differences = np.asarray(differences, dtype=float)
    if differences.ndim == 1:
        differences = differences[:, None]
    n = len(differences)
    if not 2 <= n <= 16 or not np.isfinite(differences).all():
        raise ValueError('Exact sign flips require 2–16 finite animal contrast vectors')
    signs = np.array(list(product([-1., 1.], repeat=n)))
    observed = np.abs(differences.mean(axis=0)).max()
    null = np.abs(signs @ differences / n).max(axis=1)
    # Include ties and the observed arrangement; this is full enumeration, not Monte Carlo.
    p_value = np.mean(null >= observed - 1e-12 * max(1., observed))
    return float(observed), float(p_value), len(signs)


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    if not np.isfinite(p_values).all() or ((p_values < 0) | (p_values > 1)).any():
        raise ValueError('Holm correction requires finite p-values in [0, 1]')
    order = np.argsort(p_values)
    adjusted = np.maximum.accumulate(p_values[order] * np.arange(len(order), 0, -1))
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.)
    return result


def bootstrap_mouse_weights(n_animals, samples, rng):
    """Resample whole paired mice; never independently resample the two groups."""
    draws = rng.integers(n_animals, size=(samples, n_animals))
    return np.stack([(draws == animal).sum(axis=1) / n_animals
                     for animal in range(n_animals)], axis=1)


def compare_groups(data, cfg):
    summaries, animals, recordings, curves = [], [], [], []
    rng = np.random.default_rng(cfg.seed)
    tail = (1. - cfg.confidence_level) / 2.
    for comparison, field, first, second, level in COMPARISONS:
        used, support = matched_samples(data, field, first, second, level)
        support.insert(0, 'comparison', comparison)
        recordings.append(support)
        n_animals = used.animal.nunique()
        weights = bootstrap_mouse_weights(n_animals, cfg.bootstrap_samples, rng)
        for metric in ['t', 'beta']:
            for term, _ in TERMS:
                grid, cdfs, means, animal_table = animal_distributions(
                    used, field, first, second, f'{term}_{metric}')
                differences = cdfs[:, 0] - cdfs[:, 1]
                mean_differences = means[:, 0] - means[:, 1]
                distance, distribution_p, arrangements = animal_sign_flip(differences)
                _, mean_p, _ = animal_sign_flip(mean_differences)
                enough_for_interval = n_animals >= cfg.minimum_animals_for_interval
                mean_interval = np.full(2, np.nan)
                curve_interval = np.full((2, len(grid)), np.nan)
                if enough_for_interval:
                    mean_interval = np.quantile(weights @ mean_differences, [tail, 1. - tail])
                    curve_interval = np.quantile(weights @ differences, [tail, 1. - tail], axis=0)
                average = differences.mean(axis=0)
                mean_difference = mean_differences.mean()
                leave_one_out = (differences.sum(axis=0)[None, :] - differences) / (n_animals - 1)
                leave_one_out_mean = (mean_differences.sum() - mean_differences) / (n_animals - 1)
                summaries.append(dict(
                    comparison=comparison, metric=metric, term=term, group_a=first, group_b=second,
                    animals=n_animals, recordings=used.recording.nunique(), match_level=level,
                    neurons_a=int(used[field].eq(first).sum()), neurons_b=int(used[field].eq(second).sum()),
                    distribution_distance=distance, distribution_p=distribution_p,
                    sign_flip_arrangements=arrangements, smallest_possible_two_sided_p=2. / arrangements,
                    mean_a=means[:, 0].mean(), mean_b=means[:, 1].mean(), mean_a_minus_b=mean_difference,
                    mean_p=mean_p, mean_bootstrap_lower=mean_interval[0], mean_bootstrap_upper=mean_interval[1],
                    interval_status='exploratory_few_mice' if enough_for_interval else 'not_reported_fewer_than_3_mice',
                    animals_positive=int((mean_differences > 0).sum()),
                    animals_negative=int((mean_differences < 0).sum()),
                    leave_one_mouse_out_mean_min=leave_one_out_mean.min(),
                    leave_one_mouse_out_mean_max=leave_one_out_mean.max(),
                    leave_one_mouse_out_distance_min=np.abs(leave_one_out).max(axis=1).min(),
                    leave_one_mouse_out_distance_max=np.abs(leave_one_out).max(axis=1).max()))
                animal_table['comparison'] = comparison
                animal_table['metric'] = metric
                animal_table['term'] = term
                animal_table['mean_a'] = means[:, 0]
                animal_table['mean_b'] = means[:, 1]
                animal_table['mean_a_minus_b'] = mean_differences
                animal_table['distribution_distance'] = np.abs(differences).max(axis=1)
                animals.append(animal_table)
                curve = pd.DataFrame(dict(comparison=comparison, metric=metric, term=term,
                                          value=grid, cdf_a=cdfs[:, 0].mean(axis=0),
                                          cdf_b=cdfs[:, 1].mean(axis=0), cdf_a_minus_b=average,
                                          pointwise_bootstrap_lower=curve_interval[0],
                                          pointwise_bootstrap_upper=curve_interval[1]))
                for index, animal in enumerate(animal_table.animal):
                    curve[f'animal_{animal}_difference'] = differences[index]
                curves.append(curve)
        print(f'{first}/{second}: {len(used)} neurons, {used.recording.nunique()} recordings, '
              f'{n_animals} paired mice; matched by {level}.')
    summary = pd.DataFrame(summaries)
    # Nine whole-distribution tests per metric; signed-mean tests are a separate secondary family.
    for _, indices in summary.groupby('metric').groups.items():
        for statistic in ['distribution', 'mean']:
            summary.loc[indices, f'{statistic}_p_holm'] = holm_adjust(summary.loc[indices, f'{statistic}_p'])
    return summary, pd.concat(animals, ignore_index=True), pd.concat(recordings, ignore_index=True), pd.concat(curves, ignore_index=True)


def draw_distribution_differences(curves, path, metric, linear_threshold, dpi):
    selected = curves.loc[curves.metric.eq(metric)]
    limit = max(2., np.abs(selected.value).max() * 1.1)
    animal_fields = [field for field in selected.columns if field.startswith('animal_')]
    y_limit = max(10., np.ceil(np.nanmax(np.abs(selected[animal_fields].to_numpy())) * 110. / 10.) * 10.)
    with plt.rc_context({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(3, 3, figsize=(14.5, 9.), sharex=True, sharey=True, layout='constrained')
        for row, (comparison, _, first, second, _) in enumerate(COMPARISONS):
            for column, (term, label) in enumerate(TERMS):
                part = selected.loc[selected.comparison.eq(comparison) & selected.term.eq(term)]
                ax = axes[row, column]
                for field in part.columns:
                    if field.startswith('animal_') and part[field].notna().any():
                        ax.step(part.value, part[field] * 100., where='post', color='#aaa', lw=.9, alpha=.8)
                if part.pointwise_bootstrap_lower.notna().any():
                    ax.fill_between(part.value, part.pointwise_bootstrap_lower * 100.,
                                    part.pointwise_bootstrap_upper * 100., step='post',
                                    color='#347eb8', alpha=.14, linewidth=0)
                ax.step(part.value, part.cdf_a_minus_b * 100., where='post', color='#222', lw=1.8)
                ax.axhline(0, color='.5', lw=.8, ls='--', zorder=0)
                ax.axvline(0, color='.7', lw=.6, zorder=0)
                ax.grid(axis='y', alpha=.1)
                if row == 0:
                    ax.set_title(label)
            axes[row, 0].set_ylabel(f'{first} − {second}\nCDF difference (pp)')
        axes[0, 0].set(xlim=(-limit, limit), ylim=(-y_limit, y_limit))
        axes[0, 0].set_xscale('symlog', linthresh=linear_threshold, linscale=.5)
        ticks = np.array([-30, -10, -3, -1, 0, 1, 3, 10, 30])
        axes[0, 0].set_xticks(ticks[np.abs(ticks) < limit])
        axes[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}'))
        axes[0, 0].xaxis.set_minor_locator(NullLocator())
        for ax in axes[-1]:
            ax.set_xlabel('t-statistic (signed log)' if metric == 't' else 'Coefficient (Hz; signed log)')
        handles = [Line2D([], [], color='#aaa', label='Individual mice'),
                   Line2D([], [], color='#222', lw=1.8, label='Across-mouse mean'),
                   Patch(facecolor='#347eb8', alpha=.14, label='95% pointwise mouse-bootstrap interval')]
        fig.legend(handles=handles, loc='outside upper center', frameon=False, ncol=3, fontsize=10)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)


def run(cfg):
    if not 0 < cfg.confidence_level < 1 or cfg.bootstrap_samples < 1000 or cfg.minimum_animals_for_interval < 3:
        raise ValueError('Specify a valid confidence level, at least 1,000 bootstrap draws, and at least 3 mice for intervals')
    if not np.isfinite(cfg.signed_log_linear_threshold) or cfg.signed_log_linear_threshold <= 0 or cfg.dpi <= 0:
        raise ValueError('Figure threshold and resolution must be positive')
    data, fit_cfg, cfg.unit_filters = load_validated_results(cfg.source_results, cfg.get('unit_filters'))
    shown = data.loc[data.plotted]
    summary, animals, recordings, curves = compare_groups(shown, cfg)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / 'comparison_summary.csv', index=False)
    animals.to_csv(output / 'animal_effects.csv', index=False)
    recordings.to_csv(output / 'recording_support.csv', index=False)
    curves.to_csv(output / 'distribution_differences.csv', index=False)
    for metric in ['t', 'beta']:
        draw_distribution_differences(curves, output / f'{metric}_distribution_differences.png',
                                      metric, cfg.signed_log_linear_threshold, cfg.dpi)
    for field in ['recording_root', 'regions', 'labels', 'model', 'window', 'window_s', 'uncertainty', 'validation']:
        cfg[field] = fit_cfg[field]
    cfg.inference = dict(
        statistic='Maximum absolute difference of group CDFs, with equal mouse and within-mouse recording weights',
        test='All 2^M whole-mouse sign flips; no independent neuron or recording shuffling',
        assumptions='Independent mice; joint mouse contrast curves symmetric about zero under the null',
        matching='D1/D2 and CP/ACB within recordings; hemisphere within mice, across distinct recordings',
        multiplicity='Holm across 9 distribution comparisons per metric; separate secondary family of 9 mean comparisons per metric',
        intervals='Exploratory paired whole-mouse percentile bootstrap; curve bands are pointwise, uncorrected, and not a significance test',
        limitations='Only 4 mice (2 for hemisphere); bootstrap coverage is uncertain; no interval for 2 mice; observational comparisons are not causal',
        weighting='Each mouse has equal weight; each eligible recording within a mouse/group has equal weight; each neuron within a recording/group has equal weight')
    OmegaConf.save(cfg, output / 'config.yaml')
    print(summary[['comparison', 'metric', 'term', 'distribution_distance', 'distribution_p',
                   'distribution_p_holm', 'mean_a_minus_b', 'animals_positive', 'animals_negative']].round(4).to_string(index=False))
    print(f'Saved comparisons and figures in {output}')
