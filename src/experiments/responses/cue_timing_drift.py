"""Local cue-evoked peaks/troughs with trial-bootstrap timing intervals."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import uniform_filter1d
from scipy.stats import theilslopes

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units

GROUPS = ['Approximately stable', 'Shifts earlier', 'Shifts later',
          'Variable / non-monotonic', 'Limited timing support']


def load_trials(cfg):
    with Recording(cfg.recording) as recording:
        trials, info = audit_trials(recording)
        _, units = selected_units(recording, cfg.regions, cfg.sorting)
        units = units.sort_values(['ccf_acronym', 'ccf_dv', 'id']).reset_index(drop=True)
        trials = trials.loc[
            trials.usable & np.isfinite(trials.goCue_start_time)
            & (trials.goCue_start_time - cfg.before_s >= trials.start_time)
            & (trials.goCue_start_time + cfg.after_s <= trials.stop_time)
            & (trials.goCue_start_time - cfg.before_s >= 0)
            & (trials.goCue_start_time + cfg.after_s <= info['opto_start_s'])
        ].sort_values('goCue_start_time').reset_index(drop=True)
        if not len(trials):
            raise ValueError('No complete eligible trials')
        bins = round((cfg.before_s + cfg.after_s) / cfg.bin_size_s)
        edges = -cfg.before_s + np.arange(bins + 1) * cfg.bin_size_s
        absolute_edges = trials.goCue_start_time.to_numpy()[:, None] + info['clock']['origin_s'] + edges
        counts = np.empty((len(units), len(trials), bins), np.uint16)
        for u, row in enumerate(units.source_unit_row):
            values = np.diff(np.searchsorted(recording.spikes(int(row)), absolute_edges, side='left'), axis=1)
            if values.min() < 0 or values.max() > np.iinfo(np.uint16).max:
                raise ValueError('Invalid spike counts')
            counts[u] = values
        bounds = recording.intervals('behavior') - info['clock']['origin_s']
        identity = recording.identity
    return units, trials, counts, edges, bounds, identity


def local_timing(counts, trials, edges, cfg):
    centers = (edges[:-1] + edges[1:]) / 2
    baseline = (centers >= cfg.baseline_s[0]) & (centers < cfg.baseline_s[1])
    search = (centers >= cfg.search_s[0]) & (centers < cfg.search_s[1])
    search_times = centers[search]
    smooth = uniform_filter1d(counts.astype(np.float32) / cfg.bin_size_s,
                             size=cfg.smooth_bins, axis=-1, mode='nearest')
    response = smooth[:, :, search] - smooth[:, :, baseline].mean(2, keepdims=True)
    full = response.mean(1)
    # Fixed polarity throughout the recording prevents pause/rebound swaps.
    dominant = np.where(full.max(1) >= -full.min(1), 0, 1)
    starts = np.arange(0, trials.goCue_start_time.max() - cfg.window_s + 1e-8, cfg.step_s)
    stops = starts + cfg.window_s
    shape = (2, len(counts), len(starts))
    latency = np.full(shape, np.nan)
    amplitude = np.full(shape, np.nan)
    timing_low = np.full(shape, np.nan)
    timing_high = np.full(shape, np.nan)
    amplitude_low = np.full(shape, np.nan)
    resolvable = np.zeros(shape, bool)
    local_profiles = np.full((len(starts), len(counts), len(search_times)), np.nan, np.float32)
    rng = np.random.default_rng(cfg.seed)
    support = []
    for w, (start, stop) in enumerate(zip(starts, stops)):
        ids = np.flatnonzero(trials.goCue_start_time.ge(start) & trials.goCue_start_time.lt(stop))
        part = trials.iloc[ids]
        support.append(dict(window=w, start_min=start / 60, stop_min=stop / 60,
                            center_min=(start + stop) / 120, trials=len(ids),
                            left_choices=int(part.animal_response.eq(0).sum()),
                            right_choices=int(part.animal_response.eq(1).sum()),
                            rewarded=int(part.rewarded.eq(1).sum()),
                            choice_latency_s=float((part.choice_time - part.goCue_start_time).median())))
        if len(ids) < cfg.minimum_trials:
            continue
        local = response[:, ids].mean(1)
        local_profiles[w] = local
        weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=cfg.bootstrap_samples)
        samples = (weights.astype(np.float32) / len(ids)) @ response[:, ids].transpose(1, 0, 2).reshape(len(ids), -1)
        samples = samples.reshape(cfg.bootstrap_samples, len(counts), -1)
        enough_spikes = counts[:, ids].sum((1, 2)) >= cfg.minimum_spikes
        for direction, sign in enumerate([1, -1]):
            score = sign * local
            index = score.argmax(1)
            latency[direction, :, w] = search_times[index]
            amplitude[direction, :, w] = score[np.arange(len(counts)), index]
            sample_indices = (sign * samples).argmax(2)
            sample_times = search_times[sample_indices]
            low, high = np.quantile(sample_times, [.05, .95], axis=0)
            timing_low[direction, :, w], timing_high[direction, :, w] = low, high
            # Amplitude interval is at the observed local extremum, not each bootstrap's maximizer.
            sampled_amplitude = sign * samples[:, np.arange(len(counts)), index]
            lower = np.quantile(sampled_amplitude, .05, axis=0)
            amplitude_low[direction, :, w] = lower
            resolvable[direction, :, w] = (enough_spikes & (lower > 0)
                & (amplitude[direction, :, w] >= cfg.minimum_amplitude_hz)
                & ((high - low) <= cfg.maximum_timing_interval_s)
                & (index < len(search_times) - 1))
        print(f'Window {start/60:g}–{stop/60:g} min: {len(ids)} trials', flush=True)
    return dict(latency=latency, amplitude=amplitude, timing_low=timing_low, timing_high=timing_high,
                amplitude_low=amplitude_low, resolvable=resolvable, dominant=dominant,
                local_profiles=local_profiles, full_profiles=full, search_times=search_times), pd.DataFrame(support)


def summarize(units, arrays, support, cfg):
    times = support.center_min.to_numpy()
    rows, trajectories = [], []
    for u, unit in units.iterrows():
        for direction, name in enumerate(['peak', 'trough']):
            good = arrays['resolvable'][direction, u]
            latencies = arrays['latency'][direction, u]
            x, y = times[good], latencies[good]
            span = float(np.ptp(x)) if len(x) else 0.
            slope = intercept = r2 = spread = change = np.nan
            group = 'Limited timing support'
            if len(x) >= 3:
                fit = theilslopes(y, x)
                slope, intercept = float(fit.slope), float(fit.intercept)
                r2 = 1 - np.sum((y - (slope * x + intercept)) ** 2) / np.sum((y-y.mean())**2) if np.var(y) > 0 else 1.
                spread = float(np.quantile(y, .9) - np.quantile(y, .1))
                change = float(np.median(y[-3:]) - np.median(y[:3]))
            if len(x) >= cfg.minimum_group_windows and span >= cfg.minimum_group_span_min:
                if spread <= cfg.stable_spread_s + 1e-8:
                    group = 'Approximately stable'
                elif abs(slope * 1000) >= cfg.minimum_slope_ms_per_min and r2 >= cfg.minimum_trend_r2:
                    group = 'Shifts earlier' if slope < 0 else 'Shifts later'
                else:
                    group = 'Variable / non-monotonic'
            rows.append(dict(unit_index=u, unit_id=int(unit.id), region=unit.ccf_acronym,
                             sorting=unit.decoder_label, label=unit.label, response=name,
                             dominant=direction == arrays['dominant'][u], group=group,
                             resolved_windows=int(good.sum()), span_min=span,
                             median_latency_s=float(np.median(y)) if len(y) else np.nan,
                             timing_spread_s=spread, slope_ms_per_min=slope * 1000,
                             trend_r2=r2, late_minus_early_s=change,
                             median_response_hz=float(np.median(arrays['amplitude'][direction, u, good])) if good.any() else np.nan))
            for w in range(len(times)):
                trajectories.append(dict(unit_index=u, unit_id=int(unit.id), response=name,
                                         center_min=times[w], trials=int(support.trials.iloc[w]),
                                         latency_s=latencies[w], amplitude_hz=arrays['amplitude'][direction, u, w],
                                         timing_low_s=arrays['timing_low'][direction, u, w],
                                         timing_high_s=arrays['timing_high'][direction, u, w],
                                         resolved=bool(good[w])))
    return pd.DataFrame(rows), pd.DataFrame(trajectories)


def run(cfg):
    require_compute()
    output = Path(cfg.output)
    if output.exists():
        raise FileExistsError(output)
    units, trials, counts, edges, bounds, identity = load_trials(cfg)
    print(f'{len(units)} units, {len(trials)} trials; estimating separate peaks and troughs', flush=True)
    arrays, support = local_timing(counts, trials, edges, cfg)
    metrics, trajectories = summarize(units, arrays, support, cfg)
    output.mkdir(parents=True)
    (output / 'cache').mkdir()
    units.to_csv(output / 'units.csv', index=False)
    trials.to_csv(output / 'trials.csv', index=False)
    support.to_csv(output / 'window_support.csv', index=False)
    metrics.to_csv(output / 'timing_groups.csv', index=False)
    trajectories.to_csv(output / 'timing_trajectories.csv', index=False)
    np.savez_compressed(output / 'cache/responses.npz', counts=counts, edges_s=edges, **arrays)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_identity=identity,
        timing='Extrema of 150-ms-smoothed cue-aligned firing minus each trial\'s precue mean. This is cue-response latency, not spike–lick cross-correlation. Search 0–2 s after cue; peaks and troughs tracked independently.',
        uncertainty='5th–95th percentiles of trial-resampled extremum times within each window. Approximate descriptive intervals; extremum selection and many comparisons are not corrected. Trial bootstrap does not model trial-to-trial dependence.',
        grouping='Rule-based exploratory trajectory groups, not discovered biological clusters. Dominant polarity fixed from full-session response. Group all peak and trough traces separately; main population view uses fixed dominant polarity.',
        support='Resolvable: minimum trials and spikes, positive lower amplitude bound at observed extremum, >= minimum amplitude, timing interval <= configured width, and no upper search-boundary peak. Weak/ambiguous estimates remain in CSV/cache and unfiltered figure; no interpolation.',
        slope='Theil–Sen slope across resolvable local estimates; descriptive, not a significance test. Neighboring windows overlap.',
        limitations='Cue-aligned responses include movement/licking/outcome. Choice and time are confounded. Component amplitude changes can move extrema without a literal latency shift; examples are needed to interpret groups.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.responses.cue_timing_drift_plot import plot
    plot(cfg, units, trials, counts, edges, arrays, support, metrics)
    print(metrics.loc[metrics.dominant].groupby('group').size().to_string(), flush=True)
    print(metrics.loc[metrics.unit_id.eq(344)].to_string(index=False), flush=True)
