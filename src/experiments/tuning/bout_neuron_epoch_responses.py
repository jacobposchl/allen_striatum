"""Observed per-neuron responses in five chronological left-reward trial groups."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.experiments.tuning.bout_pc1_trajectories import load_trial_responses


def run(cfg, bin_size_ms):
    output = resolve(cfg.output) / f'within_neuron_pca_{bin_size_ms:g}ms' / 'left_reward_correlated_group'
    selected = pd.read_csv(output / 'selected_neurons.csv').sort_values('hierarchical_rank')
    ids = selected.unit_id.to_numpy()
    pca_cfg, _, all_ids, _, trials, responses, _, _ = load_trial_responses(cfg)
    unit_indices = pd.Index(all_ids).get_indexer(ids)
    assert (unit_indices >= 0).all() and len(set(ids)) == len(ids)
    trial_indices = np.flatnonzero(trials.condition.eq('left_reward'))
    chosen_trials = trials.iloc[trial_indices].reset_index(drop=True)
    np.testing.assert_array_equal(chosen_trials.condition_trial, np.arange(1, len(chosen_trials)+1))
    assert chosen_trials.onset_s.is_monotonic_increasing
    ratio = bin_size_ms/(1000*float(pca_cfg.bin_size_s))
    factor = round(ratio)
    if factor < 1 or not np.isclose(ratio, factor):
        raise ValueError('Requested bin size must be an integer multiple of source bins.')
    with np.load(resolve(pca_cfg.output) / 'cache/onset_offset_response_vectors.npz') as cache:
        source_times = [cache['onset_times_s'], cache['offset_times_s']]
    if any(len(time) % factor for time in source_times):
        raise ValueError('Both alignment windows must contain whole bins.')
    # Undo alignment-length weighting to return to baseline-subtracted observed Hz.
    hz_scale = np.concatenate([np.full(len(time), np.sqrt(len(time))) for time in source_times])
    observed = responses[trial_indices][:, unit_indices] * hz_scale
    observed = observed.reshape(len(trial_indices), len(ids), -1, factor).mean(axis=-1)
    times = [time.reshape(-1, factor).mean(axis=1) for time in source_times]
    assert np.isfinite(observed).all()
    split = len(times[0])
    change_cfg = OmegaConf.load(resolve(cfg.change_config))
    if np.isclose(bin_size_ms/1000, float(change_cfg.bin_size_s)):
        with np.load(resolve(change_cfg.output) / 'cache/response_change.npz') as cache:
            lookup = pd.Index(cache['unit_ids']).get_indexer(ids)
            assert (lookup >= 0).all()
            expected = cache['baseline_relative_response_hz'][trial_indices][:, lookup]
            np.testing.assert_allclose(observed[:, :, :split], expected, atol=1e-8)
    # Five chronological groups, not five trials per group. Include every trial once.
    groups = np.array_split(np.arange(len(chosen_trials)), 5)
    np.testing.assert_array_equal(np.concatenate(groups), np.arange(len(chosen_trials)))
    assert max(map(len, groups))-min(map(len, groups)) <= 1
    means = np.stack([observed[group].mean(axis=0) for group in groups])
    np.testing.assert_allclose(np.average(means, axis=0, weights=list(map(len, groups))),
                               observed.mean(axis=0), atol=1e-12)
    spans = np.max(np.abs(means), axis=(0, 2))
    display_spans = np.where(spans > 0, spans, 1)
    membership = pd.concat([chosen_trials.iloc[group].assign(trial_group=g+1)
                            for g, group in enumerate(groups)], ignore_index=True)
    membership.to_csv(output / 'five_epoch_trial_membership.csv', index=False)
    rows = []
    for alignment, time, segment in zip(['onset', 'offset'], times, [slice(0, split), slice(split, None)]):
        plot_responses(means[:, :, segment], time, groups, ids, display_spans, alignment, bin_size_ms, output)
        for g, group in enumerate(groups):
            for u, uid in enumerate(ids):
                rows.extend(dict(unit_id=uid, hierarchical_rank=selected.hierarchical_rank.iloc[u],
                                 trial_group=g+1, first_trial=int(group[0]+1), last_trial=int(group[-1]+1),
                                 n_trials=len(group), alignment=alignment, time_s=t,
                                 delta_rate_hz=value, display_span_hz=display_spans[u])
                            for t, value in zip(time, means[g, u, segment]))
    pd.DataFrame(rows).to_csv(output / 'five_epoch_observed_responses.csv', index=False)
    print(f'{len(ids)} neurons; all {len(chosen_trials)} left-reward trials used once; '
          f'group sizes {[len(group) for group in groups]}; no additional smoothing or PCA projection.')


def plot_responses(means, time, groups, ids, spans, alignment, bin_size_ms, output):
    fig, axes = plt.subplots(1, 5, figsize=(15, 18), sharey=True)
    fig.subplots_adjust(left=.085, right=.935, bottom=.055, top=.965, wspace=.24)
    row_positions = np.arange(len(ids))
    for g, (ax, group) in enumerate(zip(axes, groups)):
        ax.hlines(row_positions, time[0]-bin_size_ms/2000, time[-1]+bin_size_ms/2000,
                  color='#dddddd', lw=.45, zorder=0)
        ax.axvline(0, color='#777777', lw=.8, ls='--', zorder=0)
        for u, row in enumerate(row_positions):
            # One row-specific display gain shared by every group and both alignments.
            ax.plot(time, row-.40*means[g, u]/spans[u], color='#365d81', lw=.8)
        ax.set(xlim=(-.5, .5), xticks=[-.5, 0, .5],
               ylim=(len(ids)-.5, -.5), yticks=row_positions,
               title=f'Trials {group[0]+1}–{group[-1]+1}\n(n = {len(group)})')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0, labelsize=8)
        ax.tick_params(axis='x', labelsize=10)
        if g:
            ax.tick_params(labelleft=False)
    axes[0].set_yticklabels([str(uid) for uid in ids])
    axes[0].set_ylabel('Neuron ID · same order in all columns', fontsize=12, labelpad=12)
    for row, span in zip(row_positions, spans):
        axes[-1].text(1.04, row, f'±{span:.1f}', transform=axes[-1].get_yaxis_transform(),
                      ha='left', va='center', fontsize=8)
    axes[-1].text(1.04, 1.01, 'Hz span', transform=axes[-1].transAxes, fontsize=10)
    fig.supxlabel(f'Time from bout {alignment} (s)', y=.02, fontsize=14)
    path = output / f'left_reward_five_epochs_{alignment}_responses.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)


def plot_epoch_overlay(cfg, bin_size_ms):
    """Overlay chronological responses with a common scale within each neuron."""
    output = resolve(cfg.output) / f'within_neuron_pca_{bin_size_ms:g}ms' / 'left_reward_correlated_group'
    ids = pd.read_csv(output / 'selected_neurons.csv').sort_values('hierarchical_rank').unit_id.to_numpy()
    data = pd.read_csv(output / 'five_epoch_observed_responses.csv')
    data = data.loc[data.time_s.between(-.5, .5)].copy()
    assert set(data.unit_id) == set(ids)
    assert set(data.alignment) == {'onset', 'offset'}
    assert not data.duplicated(['unit_id', 'alignment', 'trial_group', 'time_s']).any()
    groups = data[['trial_group', 'first_trial', 'last_trial', 'n_trials']].drop_duplicates().sort_values('trial_group')
    np.testing.assert_array_equal(groups.trial_group, np.arange(1, 6))
    assert groups.n_trials.sum() == 129
    for _, rows in data.groupby(['unit_id', 'alignment', 'trial_group']):
        time = np.sort(rows.time_s.to_numpy())
        assert len(time) == round(1000/bin_size_ms)
        np.testing.assert_allclose(np.diff(time), bin_size_ms/1000)
    # One divisor across all five groups and both displayed alignment windows.
    # This preserves relative amplitudes and zero-baseline levels within a neuron.
    scales = data.assign(abs_rate=data.delta_rate_hz.abs()).groupby('unit_id').abs_rate.max()
    data['normalization_hz'] = data.unit_id.map(scales.where(scales.gt(0), 1))
    data['normalized_rate'] = data.delta_rate_hz/data.normalization_hz
    assert np.isfinite(data.normalized_rate).all() and data.normalized_rate.abs().max() <= 1+1e-12
    np.testing.assert_allclose(data.normalized_rate*data.normalization_hz, data.delta_rate_hz)
    fig, axes = plt.subplots(len(ids), 2, figsize=(11, 42), squeeze=False)
    fig.subplots_adjust(left=.16, right=.98, bottom=.018, top=.978, hspace=.5, wspace=.20)
    colors = plt.get_cmap('GnBu')(np.linspace(.36, .96, len(groups)))
    for row, uid in enumerate(ids):
        for col, alignment in enumerate(['onset', 'offset']):
            ax = axes[row, col]
            neuron = data.loc[data.unit_id.eq(uid) & data.alignment.eq(alignment)]
            for color, group in zip(colors, groups.itertuples(index=False)):
                curve = neuron.loc[neuron.trial_group.eq(group.trial_group)].sort_values('time_s')
                ax.plot(curve.time_s, curve.normalized_rate, color=color, lw=1.05,
                        label=f'Trials {group.first_trial}–{group.last_trial}')
            ax.axhline(0, color='#dddddd', lw=.5, zorder=0)
            ax.axvline(0, color='#999999', lw=.6, ls='--', zorder=0)
            ax.set(xlim=(-.5, .5), ylim=(-1, 1), xticks=[-.5, 0, .5], yticks=[-1, 0, 1])
            ax.set_yticklabels(['−1', '0', '+1'])
            ax.tick_params(axis='both', labelsize=7, length=2, pad=1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['left', 'bottom']].set_linewidth(.5)
            if col == 0:
                ax.set_ylabel(str(uid), rotation=0, ha='right', va='center', fontsize=9, labelpad=24)
    for col, alignment in enumerate(['onset', 'offset']):
        axes[0, col].set_title(f'Bout {alignment}', fontsize=14, pad=10)
        axes[-1, col].set_xlabel(f'Time from bout {alignment} (s)', fontsize=11)
    axes[0, 0].text(-.23, 1.20, 'Neuron ID', transform=axes[0, 0].transAxes, fontsize=9, ha='right')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.56, .999), ncol=5, frameon=False, fontsize=9, handlelength=2)
    fig.supylabel('Baseline-subtracted firing rate · normalized within neuron', x=.025, fontsize=12)
    path = output / 'left_reward_five_epochs_onset_offset_overlay.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    data.to_csv(output / 'five_epoch_overlay_responses.csv', index=False)
    print(f'Saved {path}: {len(ids)} paired rows, five curves per panel; '
          'one absolute-maximum normalization factor per neuron across both ±0.5-s windows.')
