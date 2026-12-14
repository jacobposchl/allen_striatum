"""Descriptive lag comparisons and trial-centered tests of recurring cue phase."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import read_trials


def lag_profiles(states, event_counts, dt, maximum_lag):
    rows = []
    for k in range(1, round(maximum_lag / dt) + 1):
        distance = 1 - np.einsum('ij,ij->i', states[:-k], states[k:])
        row = dict(lag_s=k * dt, mean_distance=distance.mean(), median_distance=np.median(distance))
        for name, values in event_counts.items():
            a, b = values[:-k], values[k:]
            row[f'{name}_autocorrelation'] = (np.corrcoef(a, b)[0, 1]
                if np.std(a) > 0 and np.std(b) > 0 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def phase_scores(values, groups):
    """Hold out temporal blocks and adjacent trials when predicting centered phase."""
    centered = values - values.mean(axis=1, keepdims=True)
    total = np.sum(centered ** 2)
    predicted = np.empty_like(centered)
    for group in np.unique(groups):
        test = np.flatnonzero(groups == group)
        excluded = np.unique(np.clip(np.r_[test - 1, test, test + 1], 0, len(values) - 1))
        train = np.setdiff1d(np.arange(len(values)), excluded)
        if not len(train):
            raise ValueError('Temporal holdout leaves no phase-template training trials')
        predicted[test] = centered[train].mean(axis=0)
    r2 = 1 - np.sum((centered - predicted) ** 2) / total
    phase_fraction = len(values) * np.sum(centered.mean(axis=0) ** 2) / total
    return float(r2), float(phase_fraction), predicted


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    saved = OmegaConf.load(source / 'config.yaml')
    windows = pd.read_csv(source / 'coordinates.csv')
    cache = np.load(source / 'cache/dynamic_latents.npy', mmap_mode='r')
    start, stop = np.asarray(cfg.recording_minutes, float) * 60
    keep = (windows.context_start_s >= start) & (windows.time_s <= stop)
    rows = np.flatnonzero(keep)
    times = windows.time_s.to_numpy()[rows]
    states = np.asarray(cache[rows], float)
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    dt = float(saved.stride_s)
    if not np.allclose(np.diff(times), dt):
        raise ValueError('Recurrence requires regularly sampled continuous states')
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Recording differs from cached state source')
        origin = float(recording.info['origin_s'])
        trials = read_trials(recording, origin)
        events = {name: recording.events(name) - origin
                  for name in ['left_lick', 'right_lick', 'left_reward', 'right_reward']}
    cues = trials.goCue_start_time.to_numpy()
    if not np.isfinite(cues).all() or np.any(np.diff(cues) <= 0):
        raise ValueError('Cue timeline must be finite and strictly increasing')
    events['cue'] = cues
    events['lick'] = np.sort(np.r_[events['left_lick'], events['right_lick']])
    events['reward'] = np.sort(np.r_[events['left_reward'], events['right_reward']])
    counts = {name: np.searchsorted(e, times, side='left') - np.searchsorted(e, times - saved.context_s, side='left')
              for name, e in events.items()}
    profiles = lag_profiles(states, counts, dt, cfg.maximum_lag_s)
    segment_rows = []
    for a in np.arange(start, stop, cfg.segment_s):
        mask = (times >= a) & (times < min(stop, a + cfg.segment_s))
        frame = lag_profiles(states[mask], {name: v[mask] for name, v in counts.items()}, dt, cfg.maximum_lag_s)
        frame['segment_start_min'] = a / 60
        segment_rows.append(frame)
    segments = pd.concat(segment_rows, ignore_index=True)
    # Include every consecutive recorded cue, including no-response trials. Never bridge omitted trials.
    cycle_ids = np.flatnonzero((cues[:-1] >= start) & (cues[1:] <= stop))
    phases = (np.arange(cfg.phase_bins) + .5) / cfg.phase_bins
    desired = cues[cycle_ids, None] + np.diff(cues)[cycle_ids, None] * phases[None, :]
    supported = (desired[:, 0] >= times[0]) & (desired[:, -1] <= times[-1])
    cycle_ids, desired = cycle_ids[supported], desired[supported]
    right = np.searchsorted(times, desired).clip(1, len(times) - 1)
    left = right - 1
    indices = np.where(abs(times[right] - desired) < abs(times[left] - desired), right, left)
    error = float(np.max(abs(times[indices] - desired)))
    if error > dt / 2 + 1e-6:
        raise ValueError('Missing state at a requested cue phase')
    values = states[indices]
    groups = ((cues[cycle_ids] - start) // cfg.segment_s).astype(int)
    observed, phase_fraction, prediction = phase_scores(values, groups)
    rng = np.random.default_rng(cfg.seed)
    null = []
    for _ in range(cfg.phase_shift_repeats):
        shifts = rng.integers(cfg.phase_bins, size=len(values))
        rotated = values[np.arange(len(values))[:, None],
                         (np.arange(cfg.phase_bins)[None, :] + shifts[:, None]) % cfg.phase_bins]
        null.append(phase_scores(rotated, groups)[0])
    # Time-matched comparison across adjacent cycles; diagonal = same relative cue phase.
    phase_distance = np.mean(1 - np.einsum('ipd,iqd->ipq', values[:-1], values[1:]), axis=0)
    phase_offset_distances = [np.mean(phase_distance[np.arange(cfg.phase_bins),
                              (np.arange(cfg.phase_bins) + k) % cfg.phase_bins]) for k in range(cfg.phase_bins)]
    phase_event_rows = []
    for trial_id in cycle_ids:
        edges = np.linspace(cues[trial_id], cues[trial_id + 1], cfg.phase_bins + 1)
        for name in ['left_lick', 'right_lick', 'reward']:
            histogram = np.diff(np.searchsorted(events[name], edges, side='left'))
            for phase, count, duration in zip(phases, histogram, np.diff(edges)):
                phase_event_rows.append(dict(stored_trial_index=trial_id, phase=phase, event=name,
                                             count=int(count), duration_s=duration, rate_hz=count/duration))
    phase_events = pd.DataFrame(phase_event_rows)
    cycles = trials.iloc[cycle_ids][['stored_trial_index', 'goCue_start_time', 'animal_response', 'rewarded']].copy()
    cycles['next_cue_s'] = cues[cycle_ids + 1]
    cycles['interval_s'] = cycles.next_cue_s - cycles.goCue_start_time
    cycles['segment'] = ((cycles.goCue_start_time - start) // cfg.segment_s).astype(int)
    # Trial-centered responses around each event type, with one lick-bout onset per >=1s silence.
    # Correlated event types are analyzed separately, never interpreted as independent effects.
    events['lick_bout'] = events['lick'][np.r_[True, np.diff(events['lick']) >= 1.0]]
    pc_model = PCA(n_components=2).fit(states)
    pcs = pc_model.transform(states)
    event_offsets = np.arange(-2, 4.0001, dt)
    event_aligned = []
    for name in ['cue', 'lick_bout', 'reward']:
        e = events[name]
        e = e[(e + event_offsets[0] >= times[0]) & (e + event_offsets[-1] <= times[-1])]
        desired_event = e[:, None] + event_offsets
        after = np.searchsorted(times, desired_event).clip(1, len(times) - 1)
        before = after - 1
        idx = np.where(abs(times[after] - desired_event) < abs(times[before] - desired_event), after, before)
        average = pcs[idx].mean(axis=0)
        baseline = average[event_offsets < -.5].mean(axis=0)
        for offset, point in zip(event_offsets, average - baseline):
            event_aligned.append(dict(event=name, offset_s=offset, pc1=point[0], pc2=point[1], event_count=len(e)))
    # One-second contextual overlap affects only lags <1s; all longer lags use disjoint inputs.
    summary = dict(cycles=len(values), interval_median_s=cycles.interval_s.median(),
                   interval_q25_s=cycles.interval_s.quantile(.25), interval_q75_s=cycles.interval_s.quantile(.75),
                   interval_min_s=cycles.interval_s.min(), interval_max_s=cycles.interval_s.max(),
                   fraction_intervals_5to7s=cycles.interval_s.between(5, 7).mean(),
                   phase_blocked_r2=observed, phase_fraction_trial_centered=phase_fraction,
                   phase_shift_median_r2=float(np.median(null)),
                   phase_shift_upper_tail=(1 + np.sum(np.asarray(null) >= observed)) / (len(null) + 1),
                   same_phase_adjacent_distance=float(np.trace(phase_distance) / cfg.phase_bins),
                   all_phase_adjacent_distance=float(phase_distance.mean()), max_alignment_error_s=error,
                   pc1_variance=pc_model.explained_variance_ratio_[0], pc2_variance=pc_model.explained_variance_ratio_[1])
    # Whole two-minute blocks retain local trial dependence in descriptive uncertainty.
    boot = []
    centered = values - values.mean(axis=1, keepdims=True)
    unique = np.unique(groups)
    for _ in range(cfg.bootstrap_repeats):
        chosen = rng.choice(unique, len(unique), replace=True)
        ids = np.concatenate([np.flatnonzero(groups == group) for group in chosen])
        # Resample fixed out-of-block prediction losses without fitting on duplicates.
        boot.append(1 - np.sum((centered[ids] - prediction[ids])**2) / np.sum(centered[ids]**2))
    summary['phase_blocked_r2_ci_low'], summary['phase_blocked_r2_ci_high'] = np.quantile(boot, [.025, .975])
    output.mkdir(parents=True, exist_ok=False)
    profiles.to_csv(output / 'lag_profiles.csv', index=False)
    segments.to_csv(output / 'segment_lag_profiles.csv', index=False)
    cycles.to_csv(output / 'cue_cycles.csv', index=False)
    phase_events.to_csv(output / 'phase_event_rates.csv', index=False)
    pd.DataFrame(event_aligned).to_csv(output / 'event_aligned_latents.csv', index=False)
    pd.DataFrame([summary]).to_csv(output / 'summary.csv', index=False)
    pd.DataFrame(dict(phase_blocked_r2=null)).to_csv(output / 'phase_shift_reference.csv', index=False)
    pd.DataFrame(dict(phase_offset=np.arange(cfg.phase_bins)/cfg.phase_bins,
                      mean_distance=phase_offset_distances)).to_csv(output / 'phase_offset_distances.csv', index=False)
    pd.DataFrame(dict(stored_trial_index=np.repeat(cycle_ids, cfg.phase_bins),
                      phase=np.tile(phases, len(values)), source_row=rows[indices].ravel(),
                      desired_time_s=desired.ravel(), actual_time_s=times[indices].ravel())).to_csv(output / 'phase_samples.csv', index=False)
    pd.DataFrame(phase_distance, index=phases, columns=phases).to_csv(output / 'adjacent_trial_phase_distances.csv')
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_identity=saved.source_identity, checkpoint_sha256=saved.checkpoint_sha256,
                    feature_sha256=sha256(source / 'cache/dynamic_latents.npy'),
                    representation='Original 32D states L2-normalized so squared Euclidean distance / 2 equals cosine distance.',
                    event_autocorrelation='Pearson correlation of counts in the preceding 1s at paired context endpoints, no circular wrap. Direct overlap for lags below 1s.',
                    cue_phase='20 evenly spaced cue-to-next-cue phase centers; actual consecutive cues, including no-response; cycles wholly inside crop. Nearest cached endpoint within 50ms.',
                    phase_prediction='Remove each trial mean; hold out each two-minute block and exclude immediately adjacent trials from training, then predict its phase trajectory from other blocks. R2 describes within-trial variation of normalized states, not a deployable decoder (trial centering uses whole cycle).',
                    reference='499 independent within-trial circular phase rotations with identical temporal holdouts; exploratory upper-tail fraction, not confirmation of a fixed oscillator. Bootstrap resamples five two-minute blocks of fixed held-out prediction errors.',
                    event_alignment='Baseline-subtracted mean PCs from -2 to +4s by state endpoint; baseline -2 to -0.5s. Lick bouts start after at least 1s without licks. Cue, licking and reward effects overlap.',
                    interpretation='Same data selected after inspecting recurrence. Descriptive/exploratory; no causal or independent event-encoding attribution.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.forecasting.trial_recurrence_plots import plot
    plot(cfg, profiles, segments, cycles, phase_events, phase_distance, phases,
         pd.DataFrame(event_aligned), summary, output)
    print(pd.DataFrame([summary]).to_string(index=False), flush=True)
    print(f'Saved recurrence comparisons: {output}', flush=True)
