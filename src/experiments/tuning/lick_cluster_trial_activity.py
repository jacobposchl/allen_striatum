"""Trial-averaged firing rates for fixed timing clusters and cell labels."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.lick_timing_clusters import CONDITIONS

COLORS = {'D1': '#7b3294', 'D2': '#008837', 'Unlabeled': '#777777'}


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    settings = OmegaConf.load(source / 'config.yaml')
    units = pd.read_csv(source / 'units.csv')
    membership = pd.read_csv(source / 'cluster_membership.csv')
    assert (membership.cell_label.to_numpy() == units.iloc[membership.unit_index]['label'].to_numpy()).all()
    dt = float(cfg.bin_size_s)
    bins = round((cfg.before_s + cfg.after_s) / dt)
    edges = -cfg.before_s + np.arange(bins + 1) * dt
    centers = (edges[:-1] + edges[1:]) / 2
    # Count extra bins so smoothing has real support beyond the display boundaries.
    pad = int(np.ceil(4 * cfg.smoothing_sigma_s / dt))
    padded_edges = -cfg.before_s + np.arange(-pad, bins + pad + 1) * dt
    with Recording(settings.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        trials, _ = audit_trials(recording)
        valid = trials.usable & trials.animal_response.isin([0, 1]) & trials[cfg.alignment].notna()
        complete = np.zeros(len(trials), bool)
        for start, stop in bounds:
            complete |= ((trials[cfg.alignment] + padded_edges[0] >= start)
                         & (trials[cfg.alignment] + padded_edges[-1] <= stop)).to_numpy()
        excluded = int((valid & ~complete).sum())
        trials = trials.loc[valid & complete].copy()
        trials['condition'] = np.where(trials.animal_response.eq(0), 'left_', 'right_') + np.where(trials.rewarded, 'reward', 'omission')
        absolute_edges = trials[cfg.alignment].to_numpy()[:, None] + padded_edges + origin
        means = np.full((4, len(units), bins + 2 * pad), np.nan)
        masks = [trials.condition.eq(condition).to_numpy() for condition in CONDITIONS]
        if not all(mask.any() for mask in masks):
            raise ValueError('A trial condition has no eligible trials')
        for u, unit in units.iterrows():
            spikes = recording.spikes(int(unit.source_unit_row))
            if np.any(np.diff(spikes) < 0):
                raise ValueError('Unsorted spike times')
            counts = np.diff(np.searchsorted(spikes, absolute_edges, side='left'), axis=1)
            assert (counts >= 0).all()
            for c, mask in enumerate(masks):
                means[c, u] = counts[mask].mean(0) / dt
    smoothed = gaussian_filter1d(means, sigma=cfg.smoothing_sigma_s / dt, axis=-1)
    rates = smoothed[:, :, pad:pad + bins]
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/unit_trial_means.npz', raw_rate_hz=means, padded_edges_s=padded_edges,
                        smoothed_rate_hz=rates, time_s=centers, unit_id=units.id.to_numpy())
    trials.to_csv(output / 'aligned_trials.csv', index=False)
    records = []
    max_clusters = int(membership.cluster.max())
    fig, axes = plt.subplots(max_clusters, 4, figsize=(19, 11), sharex=True, sharey=True, squeeze=False)
    for c, condition in enumerate(CONDITIONS):
        groups = membership.loc[membership.condition.eq(condition) & membership.cluster.gt(0)]
        n_trials = int(masks[c].sum())
        for cluster in range(1, max_clusters + 1):
            ax = axes[cluster - 1, c]
            selected = groups.loc[groups.cluster.eq(cluster)]
            if selected.empty:
                ax.set_visible(False)
                continue
            for label, color in COLORS.items():
                ids = selected.loc[selected.cell_label.eq(label), 'unit_index'].to_numpy()
                if not len(ids):
                    ax.plot([], [], color=color, label=f'{label}: n=0')
                    continue
                curves = rates[c, ids]
                mean = curves.mean(0)
                sem = curves.std(0, ddof=1) / np.sqrt(len(ids)) if len(ids) > 1 else np.full(bins, np.nan)
                ax.plot(centers, mean, color=color, lw=2, label=f'{label}: n={len(ids)}')
                if len(ids) > 1:
                    ax.fill_between(centers, mean-sem, mean+sem, color=color, alpha=.17, linewidth=0)
                records.extend(dict(condition=condition, cluster=cluster, cell_label=label, units=len(ids), trials=n_trials,
                                    time_s=t, mean_rate_hz=m, sem_across_units_hz=s)
                               for t, m, s in zip(centers, mean, sem))
            ax.axvline(0, color='black', ls='--', lw=1)
            ax.set(title=f'{condition.replace("_", " · ").upper()} · C{cluster}\n{len(selected)} units · {n_trials} trials',
                   xlim=(-cfg.before_s, cfg.after_s), xlabel='Time from choice lick (s)', ylabel='Firing rate (Hz)')
            ax.tick_params(labelbottom=True, labelleft=True)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle('December 10 · Choice-aligned activity within each timing cluster', fontsize=19)
    fig.tight_layout(rect=(0, .10, 1, .95), h_pad=2)
    fig.text(.045,.035,'Lines: trial mean for each unit, then equal-weight mean across units of each label. Shading: SEM across units.\n'
             f'Raw firing rate; {dt*1000:g}-ms bins, Gaussian smoothing σ={cfg.smoothing_sigma_s*1000:g} ms. Includes single + multi-units.\n'
             'All eligible trials across the session; cluster assignments unchanged. Zero is the choice lick, not reward delivery. Windows may extend beyond trial end.', fontsize=11)
    fig.savefig(output / 'cluster_choice_aligned_activity.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(records).to_csv(output / 'group_mean_activity.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(f'{len(trials)} aligned trials; {excluded} excluded at behavior boundaries. All {len(units)} unit means computed.')
    print(pd.DataFrame(records).groupby(['condition','cluster','cell_label'], sort=False)[['units','trials']].first().to_string())
