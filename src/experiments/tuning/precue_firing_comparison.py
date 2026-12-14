"""Exploratory window sensitivity with units nested in sessions and animals."""
from itertools import product

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy import stats

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters


def plot_animal_label_counts(directory, output):
    directory, output = resolve(directory), resolve(output)
    cfg = OmegaConf.load(directory / 'config.yaml')
    if OmegaConf.to_container(cfg.unit_filters) != OmegaConf.to_container(load_unit_filters()):
        raise ValueError('Source unit eligibility differs from current shared defaults')
    data = pd.read_csv(directory / 'unit_rates.csv')
    if data.global_unit_id.duplicated().any() or not data.label.isin(['D1', 'D2']).all():
        raise ValueError('Expected unique D1/D2 units')
    counts = pd.crosstab(data.animal, data.label).reindex(columns=['D1', 'D2'], fill_value=0)
    if counts.to_numpy().sum() != len(data):
        raise ValueError('Animal counts do not account for every source unit')
    proportions = counts.div(counts.sum(axis=1), axis=0) * 100
    table = counts.copy()
    table['D1_percent_within_animal'] = proportions.D1
    table['D2_percent_within_animal'] = proportions.D2
    table['percent_of_all_D1'] = counts.D1 / counts.D1.sum() * 100
    table['percent_of_all_D2'] = counts.D2 / counts.D2.sum() * 100
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'animal_label_counts.csv')
    OmegaConf.save(OmegaConf.create(dict(source=str(directory),
                                        source_config=OmegaConf.to_container(cfg, resolve=True))),
                  output / 'config.yaml')

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), layout='constrained')
    x = np.arange(len(counts))
    bottom = np.zeros(len(counts))
    for index, (label, color) in enumerate(zip(['D1', 'D2'], ['#d17b31', '#347eb8'])):
        bars = axes[0].bar(x + (index-.5)*.36, counts[label], width=.34,
                           color=color, label=f'{label} (n = {counts[label].sum()})')
        axes[0].bar_label(bars, padding=3, fontsize=10)
        axes[1].bar(x, proportions[label], bottom=bottom, width=.65, color=color)
        for position, low, value in zip(x, bottom, proportions[label]):
            axes[1].text(position, low + value/2, f'{value:.0f}%', ha='center', va='center',
                         color='white', fontsize=10, weight='bold')
        bottom += proportions[label].to_numpy()
    for ax in axes:
        ax.set(xticks=x, xticklabels=counts.index.astype(str), xlabel='Animal')
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.15)
    axes[0].set(ylabel='Number of units', ylim=(0, counts.to_numpy().max()*1.18),
                title='Units in firing-rate analysis')
    axes[0].legend(frameon=False, fontsize=10)
    axes[1].set(ylabel='Percent of D1 + D2 units', ylim=(0, 100), title='Within-animal composition')
    fig.savefig(output / 'animal_label_counts.png', dpi=200)
    plt.close(fig)
    print(table.round(1).to_string())


def compare_windows(directories, output):
    require_compute()
    summaries, contrasts, sessions, omissions, regions, configs = [], [], [], [], [], []
    reference = None
    for directory in directories:
        directory = resolve(directory)
        cfg = OmegaConf.load(directory / 'config.yaml')
        if OmegaConf.to_container(cfg.unit_filters) != OmegaConf.to_container(load_unit_filters()):
            raise ValueError('Source unit eligibility differs from current shared defaults')
        configs.append(OmegaConf.to_container(cfg, resolve=True))
        data = pd.read_csv(directory / 'unit_rates.csv').sort_values('global_unit_id')
        inventory = data[['global_unit_id', 'animal', 'session', 'region', 'label', 'n_trials']].reset_index(drop=True)
        if reference is not None:
            pd.testing.assert_frame_equal(reference, inventory)
        reference = inventory
        np.testing.assert_allclose(data.mean_rate_hz, data.spike_count / data.exposure_s)
        name = f'{cfg.window_s[0]:g} to {cfg.window_s[1]:g} s'
        a = data.loc[data.label.eq('D1'), 'mean_rate_hz'].to_numpy()
        b = data.loc[data.label.eq('D2'), 'mean_rate_hz'].to_numpy()
        welch = stats.ttest_ind(a, b, equal_var=False)
        pooled_ci = welch.confidence_interval()
        session = data.groupby(['animal', 'session', 'label']).mean_rate_hz.mean().unstack().dropna()
        session['difference_hz'] = session.D1 - session.D2
        sessions.append(session.reset_index().assign(window=name))
        animal = session.difference_hz.groupby('animal').mean()
        signs = np.array(list(product([-1, 1], repeat=len(animal))))
        null = (signs * animal.to_numpy()).mean(axis=1)
        exact_p = np.mean(np.abs(null) >= abs(animal.mean()) - 1e-12)
        # Animal-level t interval is descriptive with only four independent animals.
        animal_ci = stats.ttest_1samp(animal, 0).confidence_interval()
        summaries.append(dict(window=name, d1_units=len(a), d2_units=len(b),
                              d1_mean_hz=a.mean(), d2_mean_hz=b.mean(),
                              pooled_difference_hz=a.mean()-b.mean(),
                              pooled_ci_low=pooled_ci.low, pooled_ci_high=pooled_ci.high,
                              pooled_welch_p=welch.pvalue,
                              animals=len(animal), matched_sessions=len(session),
                              animal_difference_hz=animal.mean(),
                              animal_ci_low=animal_ci.low, animal_ci_high=animal_ci.high,
                              animal_sign_flip_p=exact_p))
        contrasts.append(animal.rename('difference_hz').reset_index().assign(window=name))
        for omitted in sorted(data.animal.unique()):
            part = data.loc[data.animal.ne(omitted)].groupby('label').mean_rate_hz.mean()
            omissions.append(dict(window=name, omitted_animal=omitted,
                                  pooled_difference_hz=part.D1-part.D2))
        region = data.groupby(['region', 'label']).mean_rate_hz.agg(['size', 'mean', 'median'])
        regions.append(region.reset_index().assign(window=name))
    summary = pd.DataFrame(summaries)
    animal_table = pd.concat(contrasts, ignore_index=True)
    output = resolve(output)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / 'window_comparison.csv', index=False)
    animal_table.to_csv(output / 'animal_contrasts.csv', index=False)
    pd.concat(sessions).to_csv(output / 'session_contrasts.csv', index=False)
    pd.DataFrame(omissions).to_csv(output / 'leave_one_animal_out.csv', index=False)
    pd.concat(regions).to_csv(output / 'region_summary.csv', index=False)
    OmegaConf.save(OmegaConf.create(dict(
        sources=configs, comparison='exploratory_window_sensitivity',
        pooled_test='two_sided_Welch_independent_units',
        animal_test='two_sided_exact_sign_flip_of_mean_within_session_D1_minus_D2',
        animal_weighting='equal_sessions_with_both_labels_then_equal_animals',
        animal_interval='95_percent_t_interval_df_animals_minus_one',
    )), output / 'config.yaml')

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(6.4, 3.5), layout='constrained')
    animal_ids = sorted(animal_table.animal.unique())
    for index, (name, part) in enumerate(animal_table.groupby('window', sort=False)):
        part = part.set_index('animal').loc[animal_ids]
        ax.scatter(part.difference_hz, np.arange(len(animal_ids)) + (index-.5)*.18,
                   label=name, color=['#555555', '#8b5a9e'][index], s=44)
    ax.axvline(0, color='#888888', lw=1, ls='--')
    ax.set(yticks=np.arange(len(animal_ids)), yticklabels=animal_ids,
           xlabel='Within-session D1 − D2 mean rate (Hz)', ylabel='Animal')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(output / 'animal_contrasts.png', dpi=200)
    plt.close(fig)
    print(summary.to_string(index=False))
    print('\nAnimal contrasts (Hz):\n' + animal_table.to_string(index=False))
    print('\nLeave-one-animal-out pooled contrasts:\n' + pd.DataFrame(omissions).to_string(index=False))
    print('\nRegion summaries:\n' + pd.concat(regions).to_string(index=False))
