"""Behavioral annotation summaries without neural-model trial exclusions."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.experiments.tuning.behavior_annotations_plot import draw_animals


def expected_baited_rewards(probabilities):
    """Allen's expected fix-and-sample benchmark, evaluated at each trial's schedule.

    Matches _reward_optimal_forager_baiting in the source linked in the config.
    This is a schedule-informed reference, not fitted animal values or percent correct.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError('Expected a trials-by-two reward probability array')
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError('Reward probabilities must be finite and within [0, 1]')
    low, high = probabilities.min(axis=1), probabilities.max(axis=1)
    rate = high.copy()
    baited = (low > 0) & (high < 1)
    m = np.floor(np.log1p(-high[baited]) / np.log1p(-low[baited]))
    rate[baited] += (1 - (1 - low[baited]) ** (m + 1) - high[baited] ** 2) / (m + 1)
    return float(rate.sum())


def lick_distributions(trials, side_licks, domain, cfg):
    """Counts / observed seconds, censoring gaps and neighboring trial cues."""
    low, high = map(float, cfg.window_s)
    dt = float(cfg.bin_s)
    n_bins = int(round((high - low) / dt))
    edges = low + np.arange(n_bins + 1) * dt
    if n_bins < 1 or not np.isclose(edges[-1], high) or cfg.smoothing_sigma_s < 0:
        raise ValueError('Invalid lick window, bin width, or smoothing width')
    cues = trials.goCue_start_time.to_numpy(float)
    left_edges, right_edges = cues[:, None] + edges[:-1], cues[:, None] + edges[1:]
    if cfg.censor_at_adjacent_cues:
        left_edges = np.maximum(left_edges, np.r_[-np.inf, cues[:-1]][:, None])
        right_edges = np.minimum(right_edges, np.r_[cues[1:], np.inf][:, None])
    exposure = np.zeros_like(left_edges)
    counts = np.zeros((2, len(trials), n_bins), dtype=int)
    for start, stop in domain:
        lo = np.maximum(left_edges, start)
        hi = np.maximum(lo, np.minimum(right_edges, stop))
        exposure += hi - lo
        for side, licks in enumerate(side_licks):
            counts[side] += np.searchsorted(licks, hi) - np.searchsorted(licks, lo)
    if np.any(exposure > dt + 1e-8) or np.any((counts > 0) & (exposure[None] == 0)):
        raise ValueError('Lick counts and available exposure disagree')
    rows = []
    for condition in ['reward', 'omission', 'no_response']:
        keep = trials.condition.eq(condition).to_numpy()
        if cfg.exclude_autowater:
            keep &= ~trials.autowater.to_numpy()
        seconds = exposure[keep].sum(axis=0)
        contributors = (exposure[keep] > 1e-9).sum(axis=0)
        for side, name in enumerate(['left', 'right']):
            total = counts[side, keep].sum(axis=0)
            raw_rate = np.divide(total, seconds, out=np.full(n_bins, np.nan), where=seconds > 0)
            smooth_counts, smooth_seconds = total.astype(float), seconds
            if cfg.smoothing_sigma_s:
                sigma = float(cfg.smoothing_sigma_s) / dt
                smooth_counts = gaussian_filter1d(smooth_counts, sigma, mode='constant', truncate=4)
                smooth_seconds = gaussian_filter1d(seconds, sigma, mode='constant', truncate=4)
            rate = np.divide(smooth_counts, smooth_seconds, out=np.full(n_bins, np.nan),
                             where=smooth_seconds > 0)
            for j in range(n_bins):
                rows.append(dict(condition=condition, side=name, time_s=(edges[j]+edges[j+1])/2,
                                 trials=int(keep.sum()), contributing_trials=int(contributors[j]),
                                 exposure_s=seconds[j], lick_count=int(total[j]),
                                 raw_licks_per_s=raw_rate[j], smoothed_licks_per_s=rate[j]))
    return pd.DataFrame(rows)


def collect_session(recording, cfg):
    trials = recording.trials.copy()
    required = ['start_time', 'stop_time', 'delay_start_time', 'goCue_start_time',
                'reward_outcome_time', 'animal_response', 'reward_probabilityL',
                'reward_probabilityR', 'rewarded_historyL', 'rewarded_historyR',
                'auto_waterL', 'auto_waterR', 'response_duration', 'auto_train_curriculum_name']
    if set(required) - set(trials):
        raise ValueError(f'Missing trial annotations: {set(required) - set(trials)}')
    numeric = [c for c in required if c != 'auto_train_curriculum_name']
    if not np.isfinite(trials[numeric].to_numpy(float)).all():
        raise ValueError('Missing or nonfinite required behavioral annotations')
    if not trials.animal_response.isin([0, 1, 2]).all():
        raise ValueError('Unrecognized response codes')
    if not trials[['rewarded_historyL', 'rewarded_historyR', 'auto_waterL', 'auto_waterR']].isin([0, 1]).all().all():
        raise ValueError('Reward and autowater annotations must be binary')
    if not trials.auto_train_curriculum_name.eq('Uncoupled Baiting').all():
        raise ValueError('This overview expects the verified Uncoupled Baiting task')
    domain = recording.intervals(cfg.domain)
    timing = (trials.stop_time.gt(trials.start_time)
              & trials.goCue_start_time.ge(trials.start_time)
              & trials.goCue_start_time.lt(trials.stop_time)
              & trials.delay_start_time.ge(trials.start_time)
              & trials.delay_start_time.lt(trials.goCue_start_time))
    covered = np.zeros(len(trials), dtype=bool)
    for start, stop in domain:
        covered |= trials.start_time.ge(start - 1e-7) & trials.stop_time.le(stop + 1e-7)
    if not timing.all() or not covered.all() or np.any(np.diff(trials.goCue_start_time) <= 0):
        raise ValueError('Trial timing or behavior-domain coverage needs review')
    trials['responded'] = trials.animal_response.isin([0, 1])
    trials['rewarded'] = trials.rewarded_historyL.eq(1) | trials.rewarded_historyR.eq(1)
    trials['autowater'] = trials.auto_waterL.eq(1) | trials.auto_waterR.eq(1)
    if (trials.rewarded & ~trials.responded & ~trials.autowater).any():
        raise ValueError('An ordinary no-response trial unexpectedly received a reward')
    wrong_side = ((trials.animal_response.eq(0) & trials.rewarded_historyR.eq(1))
                  | (trials.animal_response.eq(1) & trials.rewarded_historyL.eq(1)))
    if (wrong_side & ~trials.autowater).any():
        raise ValueError('An ordinary reward is annotated on the unchosen side')
    trials['condition'] = np.select([~trials.responded, trials.rewarded],
                                    ['no_response', 'reward'], default='omission')
    trials['elapsed_minutes'] = (trials.goCue_start_time - domain[0, 0]) / 60
    latency = trials.reward_outcome_time - trials.goCue_start_time
    valid_latency = trials.responded & latency.ge(0) & latency.le(trials.response_duration)
    trials['response_latency_s'] = latency.where(valid_latency)
    side_licks = [recording.events(f'{side}_lick') for side in ['left', 'right']]
    combined = np.sort(np.concatenate(side_licks))
    trials['delay_licks'] = (np.searchsorted(combined, trials.goCue_start_time)
                            - np.searchsorted(combined, trials.delay_start_time))
    rolling = dict(window=int(cfg.rolling_trials), min_periods=int(cfg.rolling_minimum_trials))
    trials['rolling_no_response_pct'] = 100 * (~trials.responded).rolling(**rolling).mean()
    trials['rolling_latency_s'] = trials.response_latency_s.rolling(**rolling).median()
    eligible = trials.responded & ~trials.autowater
    benchmark = expected_baited_rewards(trials.loc[eligible, ['reward_probabilityL', 'reward_probabilityR']])
    if not eligible.any() or benchmark <= 0:
        raise ValueError('No eligible choices for the efficiency benchmark')
    metadata = dict(recording=recording.path.stem, animal=str(recording.info['animal']),
                    session=str(recording.info['session']), date=str(recording.info['session'])[:10])
    summary = dict(**metadata, source_identity=recording.identity, trials=len(trials),
                   behavior_minutes=float(np.diff(domain, axis=1).sum()/60),
                   elapsed_minutes=float((domain[-1, 1]-domain[0, 0])/60),
                   responded_trials=int(trials.responded.sum()),
                   rewarded_trials=int(trials.rewarded.sum()),
                   no_response_trials=int((~trials.responded).sum()),
                   response_pct=float(100*trials.responded.mean()),
                   no_response_pct=float(100*(~trials.responded).mean()),
                   left_choice_pct=float(100*trials.loc[trials.responded, 'animal_response'].eq(0).mean()),
                   median_latency_s=float(trials.response_latency_s.median()),
                   invalid_latency_trials=int((trials.responded & ~valid_latency).sum()),
                   delay_lick_trial_pct=float(100*trials.delay_licks.gt(0).mean()),
                   autowater_trials=int(trials.autowater.sum()), efficiency_trials=int(eligible.sum()),
                   benchmark_expected_rewards=benchmark,
                   foraging_efficiency_pct=float(100*trials.loc[eligible, 'rewarded'].sum()/benchmark))
    licks = lick_distributions(trials, side_licks, domain, cfg.licks)
    trials = trials.assign(**metadata)
    licks = licks.assign(**metadata)
    return summary, trials, licks


def run(cfg):
    require_compute()
    if (cfg.domain != 'behavior' or cfg.foraging_efficiency.benchmark != 'allen_expected_baited_forager'
            or not cfg.foraging_efficiency.exclude_no_response or not cfg.foraging_efficiency.exclude_autowater):
        raise ValueError('The specified behavioral selection or efficiency benchmark is unsupported')
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise ValueError('No session files found')
    summaries, trials, licks = [], [], []
    for path in paths:
        with Recording(path) as recording:
            summary, session_trials, session_licks = collect_session(recording, cfg)
        summaries.append(summary); trials.append(session_trials); licks.append(session_licks)
        print(f'{summary["animal"]} {summary["date"]}: {summary["trials"]} trials, '
              f'{summary["no_response_pct"]:.1f}% no response', flush=True)
    summary = pd.DataFrame(summaries).sort_values(['animal', 'session']).reset_index(drop=True)
    if summary.duplicated(['animal', 'session']).any():
        raise ValueError('Multiple recording files per session require explicit event deduplication')
    trials, licks = pd.concat(trials, ignore_index=True), pd.concat(licks, ignore_index=True)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output/'session_summary.csv', index=False)
    columns = ['recording', 'animal', 'session', 'date', 'source_trial_row',
               'elapsed_minutes', 'animal_response', 'condition', 'autowater',
               'reward_probabilityL', 'reward_probabilityR', 'response_latency_s',
               'delay_licks', 'rolling_no_response_pct', 'rolling_latency_s']
    trials[columns].to_csv(output/'trial_annotations.csv', index=False)
    licks.to_csv(output/'cue_aligned_lick_rates.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    paths = draw_animals(summary, trials, licks, cfg, output)
    print(f'Saved {len(paths)} animal figures to {output}', flush=True)
