"""Context-specific local lick correlations for all recorded CP/ACB units."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units
from src.experiments.tuning.lick_context_tuning import profile_correlations
from src.experiments.tuning.movement_licking import moving_average
from src.experiments.tuning.running_correlation import common_lag_mask

CONDITIONS = ['left_reward', 'left_omission', 'right_reward', 'right_omission']


def prepare(cfg):
    source = Path(cfg.unit_source) if cfg.unit_source else None
    settings = OmegaConf.load(source / 'config.yaml') if source else None
    units = pd.read_csv(source / 'units.csv') if source else None
    dt = float(cfg.bin_size_s)
    half = int(cfg.smooth_bins) // 2
    lag_bins = np.arange(-round(cfg.maximum_lag_s / dt), round(cfg.maximum_lag_s / dt) + 1)
    with Recording(cfg.recording) as recording:
        if settings is not None and recording.identity != settings.source_identity:
            raise ValueError('Recording differs from the source unit table')
        if units is None:
            _, units = selected_units(recording, ['CP', 'ACB'], ['sua', 'mua'])
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        trials, _ = audit_trials(recording)
        valid = trials.loc[trials.usable & trials.animal_response.isin([0, 1])]
        edges = np.arange(0, bounds[-1, 1], dt)
        times = (edges[:-1] + edges[1:]) / 2
        behavior = np.zeros(len(times), bool)
        for start, stop in bounds:
            behavior |= (edges[:-1] >= start) & (edges[1:] <= stop)
        common = common_lag_mask(behavior, [lag_bins.min() - half, lag_bins.max() + half])
        trial_ids = np.full(len(times), -1, int)
        for trial in valid.itertuples():
            trial_ids[(times >= trial.goCue_start_time) & (times < trial.stop_time)] = trial.Index
        masks = []
        for side, reward in [(0, 1), (0, 0), (1, 1), (1, 0)]:
            ids = valid.index[valid.animal_response.eq(side) & valid.rewarded.eq(reward)]
            masks.append(common & np.isin(trial_ids, ids))
        masks = np.asarray(masks)
        spikes = np.array([np.diff(np.searchsorted(recording.spikes(int(row)) - origin, edges)) / dt
                           for row in units.source_unit_row])
        events = np.sort(np.concatenate([recording.events(side + '_lick') - origin for side in ['left', 'right']]))
        contact_counts = np.histogram(events, edges)[0]
        event_kind = cfg.get('event_kind', 'all_licks')
        if event_kind == 'bout_onset':
            # Detect on the complete event train, before any trial/context filtering.
            events = events[np.r_[True, np.diff(events) > float(cfg.bout_gap_s)]]
        elif event_kind != 'all_licks':
            raise ValueError(f'Unknown lick event kind: {event_kind}')
        lick_counts = np.histogram(events, edges)[0]
    y = moving_average(spikes, cfg.smooth_bins)
    x = moving_average(lick_counts / dt, cfg.smooth_bins)
    starts = np.arange(0, times[-1] - cfg.window_s + dt, cfg.step_s)
    stops = starts + cfg.window_s
    print(f'Computing four trial-type profiles for {len(units)} units and {len(starts)} windows', flush=True)
    full, local = profile_correlations(x, y, masks, times, lag_bins, starts, stops, cfg)
    # Compare the new all-unit computation with the existing fixed cohort before masking.
    if cfg.reference_source and event_kind == 'all_licks':
        reference = Path(cfg.reference_source)
        fixed_units = pd.read_csv(reference / 'selected_units.csv')
        source_indices = units.reset_index().set_index('source_unit_row').loc[fixed_units.source_unit_row, 'index'].to_numpy()
        with np.load(reference / 'cache/profiles.npz') as old:
            np.testing.assert_allclose(full[:, :, source_indices], old['full'][:, 2:], atol=1e-7, equal_nan=True)
            if np.array_equal(starts, old['starts']) and np.array_equal(stops, old['stops']):
                old_local = old['local'][:, 2:]
                matching = np.isfinite(old_local)
                np.testing.assert_allclose(local[:, :, :, source_indices][matching], old_local[matching], atol=1e-7)
    support = []
    for condition, name in enumerate(CONDITIONS):
        for w, (start, stop) in enumerate(zip(starts, stops)):
            mask = masks[condition] & (times >= start) & (times < stop)
            count = int(lick_counts[mask].sum())
            exposure = mask.sum() * dt
            n_trials = len(np.unique(trial_ids[mask]))
            event_trials = len(np.unique(trial_ids[mask & (lick_counts > 0)]))
            trial_support = event_trials if event_kind == 'bout_onset' else n_trials
            supported = exposure >= cfg.minimum_exposure_s and count >= cfg.minimum_licks and trial_support >= cfg.minimum_trials
            if not supported:
                local[:, condition, w] = np.nan
            support.append(dict(condition=name, window=w, center_min=(start + stop) / 120,
                                trials=n_trials, trials_with_events=event_trials, event_kind=event_kind, event_count=count,
                                lick_contacts=int(contact_counts[mask].sum()), exposure_s=exposure, supported=supported))
    # Arrays used for clustering have shape condition x unit x window.
    profiles = local[1].transpose(0, 2, 1, 3)
    best = np.argmax(np.nan_to_num(abs(profiles), nan=-1), axis=-1)
    signed_r = np.take_along_axis(profiles, best[..., None], axis=-1)[..., 0]
    lag = lag_bins[best] * dt
    supported = np.isfinite(signed_r) & (abs(signed_r) >= cfg.minimum_abs_r)
    lag = np.where(supported, lag, np.nan)
    boundary = supported & ((best == 0) | (best == len(lag_bins) - 1))
    rows = []
    for c, condition in enumerate(CONDITIONS):
        for u in range(len(units)):
            for w in range(len(starts)):
                rows.append(dict(condition=condition, unit_index=u, unit_id=int(units.id.iloc[u]),
                                 window=w, center_min=(starts[w] + stops[w]) / 120,
                                 peak_r=signed_r[c, u, w], peak_lag_s=lag[c, u, w],
                                 eligible=bool(supported[c, u, w]), boundary_peak=bool(boundary[c, u, w])))
    return units, full[1], profiles, signed_r, lag, boundary, starts, stops, lag_bins * dt, pd.DataFrame(support), pd.DataFrame(rows)


def run(cfg):
    require_compute()
    output = Path(cfg.output)
    if output.exists():
        raise FileExistsError(output)
    data = prepare(cfg)
    units, full, profiles, signed_r, lag, boundary, starts, stops, lags, support, rows = data
    output.mkdir(parents=True)
    (output / 'cache').mkdir()
    units.to_csv(output / 'units.csv', index=False)
    support.to_csv(output / 'window_support.csv', index=False)
    rows.to_csv(output / 'unit_window_timing.csv', index=False)
    np.savez_compressed(output / 'cache/profiles.npz', full=full, profiles=profiles, signed_r=signed_r,
                        lag=lag, boundary=boundary, starts=starts, stops=stops, lags=lags)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(
        conditions=CONDITIONS,
        correlation=f"corr(combined-spout {cfg.get('event_kind', 'all_licks')} rate(t), spike_rate(t+lag)); 150-ms smoothing, separate 30-s-block means removed within each condition; positive lag means neural follow.",
        trial_definition='Usable left/right choice trials; anchors go cue inclusive to trial end exclusive. Neural lag support can extend beyond the trial, within behavior.',
        lag_definition='Lag at largest absolute correlation, retained only for |r|>=0.15 and sufficient behavioral support. Boundary peaks retained as clipped estimates, not precise +/-1-s latencies. Sign saved separately.',
        clustering='Separate k-medoids for each condition (20 starts), RMS lag difference at >=3 jointly observed windows. Uncomparable pairs assigned maximum possible lag difference; missing values never imputed as zero. Choose 2..6 clusters by silhouette subject to minimum group size, or retain one group if none qualify. Average-linkage leaf ordering is used only for display within groups. Groups are descriptive even if silhouette is low.',
        interpretation='Descriptive discovery, not a significance test or cell-type classification. Overlapping windows smooth trajectories; broad/multiple peaks can shift the maximum. Small or short-lived patterns remain visible; no held-out-trial requirement.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.tuning.lick_timing_cluster_patterns import analyze, timing_changes
    membership, summaries, selection, neighbors, distances = analyze(cfg, units, lag, signed_r, starts, stops)
    membership.to_csv(output / 'cluster_membership.csv', index=False)
    summaries.to_csv(output / 'cluster_summary.csv', index=False)
    selection.to_csv(output / 'cluster_number_comparison.csv', index=False)
    neighbors.to_csv(output / 'unit159_neighbors.csv', index=False)
    changes = timing_changes(cfg, units, lag, signed_r, starts, stops)
    changes.to_csv(output / 'unit_timing_changes.csv', index=False)
    np.savez_compressed(output / 'cache/distances.npz', **distances)
    from src.experiments.tuning.lick_timing_clusters_plot import plot
    plot(cfg, units, lag, signed_r, boundary, starts, stops, profiles, lags, membership, summaries, neighbors, changes)
    print(summaries.to_string(index=False), flush=True)
