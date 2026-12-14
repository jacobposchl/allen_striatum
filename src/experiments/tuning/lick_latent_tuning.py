"""Minute-scale lick tuning and its association with learned population state."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import read_trials
from src.experiments.tuning.lick_context_tuning import profile_correlations
from src.experiments.tuning.movement_licking import moving_average
from src.experiments.tuning.running_correlation import common_lag_mask


def prepare(cfg):
    source = Path(cfg.latent_source)
    old = Path(cfg.lick_source)
    latent_settings = OmegaConf.load(source / 'config.yaml')
    old_settings = OmegaConf.load(old / 'config.yaml')
    units = pd.read_csv(old / 'units.csv')
    coordinates = pd.read_csv(source / 'coordinates.csv')
    states = np.load(source / 'cache/dynamic_latents.npy')
    if states.shape != (len(coordinates), latent_settings.state_dim):
        raise ValueError('Latents and coordinates do not match')
    if not np.isfinite(states).all() or np.any(np.linalg.norm(states, axis=1) == 0):
        raise ValueError('Invalid latent vectors')
    # Normalize each original state consistently with previous cosine analyses.
    states = states / np.linalg.norm(states, axis=1, keepdims=True)
    dt = float(cfg.bin_size_s)
    lag_bins = np.arange(-round(cfg.maximum_lag_s / dt), round(cfg.maximum_lag_s / dt) + 1)
    half = int(cfg.smooth_bins) // 2
    with Recording(cfg.recording) as recording:
        if recording.identity != latent_settings.source_identity or recording.identity != old_settings.source_identity:
            raise ValueError('Cached analyses use a different recording identity')
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        edges = np.arange(0, bounds[-1, 1], dt)
        times = (edges[:-1] + edges[1:]) / 2
        behavior = np.zeros(len(times), bool)
        for start, stop in bounds:
            behavior |= (edges[:-1] >= start) & (edges[1:] <= stop)
        spikes = np.array([np.diff(np.searchsorted(recording.spikes(int(row)) - origin, edges)) / dt
                           for row in units.source_unit_row])
        side_events = [recording.events(side + '_lick') - origin for side in ['left', 'right']]
        side_counts = np.array([np.histogram(values, edges)[0] for values in side_events])
        rewards = np.concatenate([recording.events(side + '_reward') - origin for side in ['left', 'right']])
        speed_t, speed = recording.signal('speed', domain='behavior')
        speed_t -= origin
        speed = abs(np.asarray(speed).ravel())
        trials = read_trials(recording, origin)
    starts = np.arange(0, times[-1] - cfg.window_s + dt, cfg.window_s)
    stops = starts + cfg.window_s
    window_id = np.floor(times / cfg.window_s).astype(int)
    common = common_lag_mask(behavior, [lag_bins.min() - half, lag_bins.max() + half])
    # Each target uses only neural and lick samples from its own minute.
    margin = (abs(lag_bins).max() + half + 1) * dt
    common &= (times % cfg.window_s >= margin) & (times % cfg.window_s < cfg.window_s - margin)
    common &= times < stops[-1]
    trial_mask = np.zeros(len(times), bool)
    for trial in trials.itertuples():
        trial_mask |= (times >= trial.goCue_start_time) & (times < trial.stop_time)
    lick_counts = side_counts.sum(0)
    x = moving_average(lick_counts / dt, cfg.smooth_bins)
    y = moving_average(spikes, cfg.smooth_bins)
    full, local = profile_correlations(x, y, np.array([common]), times, lag_bins, starts, stops, cfg)
    profiles = local[1, 0]
    full_strength = np.max(np.nan_to_num(abs(full[1, 0]), nan=-1), axis=1)
    full_strength[full_strength < 0] = np.nan
    reference = pd.read_csv(old / 'unit_summary.csv').query("side == 'both'").set_index('unit_index')
    outside_strength = reference.loc[np.arange(len(units)), 'block_centered_peak_r'].abs().to_numpy()
    selected = (full_strength >= cfg.minimum_abs_r) | (outside_strength >= cfg.minimum_abs_r)
    units['whole_behavior_peak_abs_r'] = full_strength
    units['outside_peak_abs_r'] = outside_strength
    units['selected'] = selected
    events = np.sort(np.concatenate(side_events))
    bout_onsets = events[np.r_[True, np.diff(events) > .5]]
    rows, latent_means, unit_rates = [], [], []
    for w, (start, stop) in enumerate(zip(starts, stops)):
        eligible = common & (window_id == w)
        mask = behavior & (window_id == w)
        latent_mask = (coordinates.context_start_s >= start) & (coordinates.time_s < stop)
        speed_mask = (speed_t >= start) & (speed_t < stop) & np.isfinite(speed)
        latent_means.append(states[latent_mask].mean(axis=0))
        unit_rates.append(spikes[:, mask].mean(axis=1))
        rows.append(dict(window=w, start_s=start, stop_s=stop, center_min=(start + stop) / 120,
                         exposure_s=eligible.sum() * dt, lick_contacts=int(lick_counts[eligible].sum()),
                         left_lick_hz=side_counts[0, mask].sum() / (mask.sum() * dt),
                         right_lick_hz=side_counts[1, mask].sum() / (mask.sum() * dt),
                         bout_hz=np.sum((bout_onsets >= start) & (bout_onsets < stop)) / (mask.sum() * dt),
                         reward_hz=np.sum((rewards >= start) & (rewards < stop)) / (mask.sum() * dt),
                         trial_fraction=trial_mask[mask].mean(), mean_abs_speed=speed[speed_mask].mean(),
                         population_rate_hz=spikes[:, mask].mean(), latent_windows=int(latent_mask.sum())))
    windows = pd.DataFrame(rows)
    supported = (windows.exposure_s >= cfg.minimum_exposure_s) & (windows.lick_contacts >= cfg.minimum_licks)
    profiles[~supported] = np.nan
    peak_index = np.argmax(np.nan_to_num(abs(profiles), nan=-1), axis=-1)
    signed_r = np.take_along_axis(profiles, peak_index[..., None], axis=-1)[..., 0]
    peak_lag = lag_bins[peak_index] * dt
    lag_valid = np.isfinite(signed_r) & (abs(signed_r) >= cfg.minimum_abs_r)
    lag_valid &= (peak_index > 0) & (peak_index < len(lag_bins) - 1)
    peak_lag = np.where(lag_valid, peak_lag, np.nan)
    units['magnitude_windows'] = np.isfinite(signed_r).sum(axis=0)
    units['lag_windows'] = np.isfinite(peak_lag).sum(axis=0)
    windows['supported'] = supported
    print(f'{len(units)} CP/ACB units; {selected.sum()} selected by |r| >= {cfg.minimum_abs_r}; '
          f'{supported.sum()}/{len(windows)} supported minutes', flush=True)
    return units, windows, np.asarray(latent_means), np.asarray(unit_rates), profiles, signed_r, peak_lag, lag_bins * dt


def run(cfg):
    require_compute()
    output = Path(cfg.output)
    if output.exists():
        raise FileExistsError(output)
    data = prepare(cfg)
    units, windows, latents, rates, profiles, signed_r, lag, lags = data
    output.mkdir(parents=True)
    (output / 'cache').mkdir()
    units.to_csv(output / 'units.csv', index=False)
    windows.to_csv(output / 'windows.csv', index=False)
    np.savez_compressed(output / 'cache/tuning.npz', latents=latents, rates=rates, profiles=profiles,
                        signed_r=signed_r, lag=lag, lags=lags)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(
        selection='All CP/ACB SUA+MUA with max absolute full-session 30-s-block-centered lick correlation >= threshold in either whole behavior or prior cue-excluded analysis; exploratory selection on all data.',
        target='Each nonoverlapping minute: peak absolute 150-ms-smoothed, 30-s-block-centered spike/combined-lick rate correlation over +/-1 s. Lag only if |r|>=threshold and peak is interior. Positive lag = spikes follow licking.',
        predictors='Mean of original L2-normalized 32D states with complete 1-s context inside each minute; PCA fit only on training rows in CV. Five latent PCs.',
        evaluation='Fixed ridge penalty; descriptive full-data fits and five contiguous held-out time blocks with one-minute neighboring purge. Unit selection is not cross-fitted; trained encoder saw this recording. These are encoding associations, not independent forecasts.',
        shift_control='Circularly shift latent-minute vectors by at least five minutes relative to intact targets and controls. Descriptive autocorrelation-preserving comparison, not a formal significance test.',
        limitations='Minute averaging may miss fast or rare state-specific effects. Same units contribute to targets and population latents. Correlation-peak timing also depends on lick bout shape and cue/reward overlap.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.tuning.lick_latent_tuning_models import analyze, plot
    metrics, predictions, shifts = analyze(cfg, units, windows, latents, rates, abs(signed_r), lag)
    metrics.to_csv(output / 'model_metrics.csv', index=False)
    predictions.to_csv(output / 'predictions.csv', index=False)
    shifts.to_csv(output / 'shift_controls.csv', index=False)
    plot(cfg, units, windows, metrics, predictions, shifts)
    print(metrics.groupby(['target', 'model'])[['fit_r2', 'blocked_r2']].median().to_string(), flush=True)
