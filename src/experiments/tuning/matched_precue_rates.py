"""Unit-selection sensitivity with equal D1/D2 counts within every animal."""
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import norm

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters


def matched_samples(data, draws, seed):
    """Draw without replacement within animal/label; all minority units recur."""
    counts = pd.crosstab(data.animal, data.label).reindex(columns=['D1', 'D2'], fill_value=0)
    counts['matched_per_label'] = counts.min(axis=1)
    if (counts.matched_per_label <= 0).any():
        raise ValueError('Each animal must have both labels for matched sampling')
    rng = np.random.default_rng(seed)
    selection = np.zeros((draws, len(data)), dtype=bool)
    for animal, row in counts.iterrows():
        size = int(row.matched_per_label)
        for label in ['D1', 'D2']:
            indices = np.flatnonzero(data.animal.eq(animal) & data.label.eq(label))
            if len(indices) == size:
                selection[:, indices] = True
            else:
                for draw in range(draws):
                    selection[draw, rng.choice(indices, size=size, replace=False)] = True
            if not np.all(selection[:, indices].sum(axis=1) == size):
                raise ValueError('A draw failed within-animal matching')
    return selection, counts


def run(cfg):
    require_compute()
    source = resolve(cfg.source)
    source_cfg = OmegaConf.load(source / 'config.yaml')
    filters = load_unit_filters()
    if OmegaConf.to_container(source_cfg.unit_filters) != OmegaConf.to_container(filters):
        raise ValueError('Source unit eligibility differs from current shared defaults')
    data = pd.read_csv(source / 'unit_rates.csv').sort_values('global_unit_id').reset_index(drop=True)
    rates = data.mean_rate_hz.to_numpy(float)
    if (data.empty or data.global_unit_id.duplicated().any()
            or not data.label.isin(['D1', 'D2']).all()
            or data[['animal', 'label']].isna().any().any()
            or not np.isfinite(rates).all() or (rates < 0).any()):
        raise ValueError('Expected unique, finite-rate D1/D2 units with known animals')
    np.testing.assert_allclose(rates, data.spike_count / data.exposure_s)
    draws = int(cfg.draws)
    bandwidth, tick = float(cfg.density_bandwidth_hz), float(cfg.rate_tick_spacing_hz)
    if draws < 2 or not np.isfinite([bandwidth, tick]).all() or min(bandwidth, tick) <= 0:
        raise ValueError('Require multiple draws and positive bandwidth/tick spacing')
    selection, counts = matched_samples(data, draws, int(cfg.seed))
    total = int(counts.matched_per_label.sum())
    grid = np.linspace(0, np.ceil((rates.max()+4*bandwidth)/tick)*tick, 400)
    metrics = pd.DataFrame({'draw': np.arange(draws)})
    densities, expected_means = {}, {}
    expected_variance = 0.0
    for label in ['D1', 'D2']:
        mask = data.label.eq(label).to_numpy()
        local = selection[:, mask]
        if not np.all(local.sum(axis=1) == total):
            raise ValueError('Unequal total sample sizes')
        values = rates[mask]
        weights = local.astype(float) / total
        metrics[f'{label}_mean_hz'] = weights @ values
        metrics[f'{label}_median_hz'] = np.median(
            np.broadcast_to(values, local.shape)[local].reshape(draws, total), axis=1)
        kernels = (norm.pdf((grid[None, :]-values[:, None])/bandwidth)
                   + norm.pdf((grid[None, :]+values[:, None])/bandwidth))/bandwidth
        sampled_density = weights @ kernels
        # Exact expected density avoids Monte Carlo noise in the displayed mean curve.
        inclusion = data.loc[mask, 'animal'].map(counts.matched_per_label / counts[label]).to_numpy()
        expected_density = inclusion @ kernels / total
        densities[label] = (expected_density, *np.quantile(sampled_density, [.025, .975], axis=0))
        areas = np.sum((sampled_density[:, 1:]+sampled_density[:, :-1])*np.diff(grid)/2, axis=1)
        np.testing.assert_allclose(areas, 1, atol=1e-4)
        expected_means[label] = float(inclusion @ values / total)
        for animal, row in counts.iterrows():
            part = data.loc[data.label.eq(label) & data.animal.eq(animal), 'mean_rate_hz']
            n, k = len(part), int(row.matched_per_label)
            if n > 1:
                expected_variance += k * (1-k/n) * part.var(ddof=1) / total**2
    metrics['difference_hz'] = metrics.D1_mean_hz - metrics.D2_mean_hz
    metrics['median_difference_hz'] = metrics.D1_median_hz - metrics.D2_median_hz
    expected_difference = expected_means['D1'] - expected_means['D2']
    mc_error = np.sqrt(expected_variance / draws)
    if abs(metrics.difference_hz.mean()-expected_difference) > 6*mc_error + 1e-12:
        raise ValueError('Monte Carlo mean disagrees with the exact matched expectation')
    low, high = metrics.difference_hz.quantile([.025, .975])
    summary = dict(draws=draws, units_per_label=total,
                   expected_D1_mean_hz=expected_means['D1'], expected_D2_mean_hz=expected_means['D2'],
                   expected_difference_hz=expected_difference,
                   draw_difference_mean_hz=metrics.difference_hz.mean(),
                   draw_difference_sd_hz=metrics.difference_hz.std(),
                   exact_draw_difference_sd_hz=np.sqrt(expected_variance),
                   draw_difference_q025_hz=low, draw_difference_q975_hz=high,
                   fraction_draws_D1_higher=metrics.difference_hz.gt(0).mean())
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / 'draw_rates.csv', index=False)
    counts.to_csv(output / 'animal_sample_counts.csv')
    pd.DataFrame([summary]).to_csv(output / 'summary.csv', index=False)
    cfg = OmegaConf.merge(cfg, dict(
        unit_filters=OmegaConf.to_container(filters), source_extraction=OmegaConf.to_container(source_cfg),
        source_rates_sha256=hashlib.sha256((source/'unit_rates.csv').read_bytes()).hexdigest(),
        sampling='without_replacement_within_animal_and_label',
        sample_size='minimum_label_count_per_animal',
        intervals='central_95_percent_of_unit_subsamples_not_population_confidence_intervals'))
    OmegaConf.save(cfg, output / 'config.yaml')

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    for label, color in [('D1', '#d17b31'), ('D2', '#347eb8')]:
        mean, lower, upper = densities[label]
        axes[0].fill_between(grid, lower, upper, color=color, alpha=.18)
        axes[0].plot(grid, mean, color=color, lw=2, label=f'{label} (n = {total}/draw)')
    axes[0].set(xlabel='Mean firing rate (Hz)', ylabel='Density (per Hz)',
                xlim=(0, grid[-1]), ylim=(0, None), title='Matched rate distributions')
    axes[0].xaxis.set_major_locator(MultipleLocator(tick))
    axes[0].xaxis.set_minor_locator(MultipleLocator(tick/2))
    axes[0].legend(frameon=False, fontsize=10)
    axes[1].hist(metrics.difference_hz, bins=40, density=True, color='#969ba3', alpha=.8)
    axes[1].axvline(0, color='#333333', lw=1.2, ls='--')
    axes[1].axvline(expected_difference, color='#75558c', lw=2)
    for value in [low, high]:
        axes[1].axvline(value, color='#75558c', lw=1, ls=':')
    axes[1].set(xlabel='D1 − D2 mean rate (Hz)', ylabel='Density', title='Variation across matched draws')
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.15)
    fig.suptitle(f'{source_cfg.window_s[0]:g} to {source_cfg.window_s[1]:g} s before go cue', fontsize=13)
    fig.savefig(output / 'matched_precue_rates.png', dpi=200)
    plt.close(fig)
    print(counts.to_string())
    print(pd.Series(summary).to_string())
