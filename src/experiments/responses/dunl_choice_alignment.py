"""Actual-lick alignment, paired peak shifts, and held-out Poisson template comparison."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import false_discovery_control
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.task import read_trials, match_choice_licks, selected_units
from src.data.unit_filters import load_unit_filters


def event_counts(spikes, events, edges):
    boundaries = events[:, None] + edges[None]
    return np.diff(np.searchsorted(spikes, boundaries, side='left'), axis=1)


def predict_templates(cue_counts, response_counts, latency, times, rows, cfg, seed):
    """Evaluate both alignments against exactly the same cue-relative observed spike bins."""
    rng = np.random.default_rng(seed)
    target = (times >= cfg.prediction_window_s[0]) & (times < cfg.prediction_window_s[1])
    observed = cue_counts[:, target]
    sigma = cfg.smoothing_s / cfg.bin_size_s
    log_gain = np.zeros(len(rows))
    scored = np.zeros(len(rows), dtype=int)
    block = rows // 5
    for _ in range(cfg.cv_repeats):
        unique = rng.permutation(np.unique(block))
        mapping = {value: i % 5 for i, value in enumerate(unique)}
        folds = np.array([mapping[value] for value in block])
        for fold in range(5):
            test = folds == fold
            if not test.any():
                continue
            train = ~test & (np.abs(rows[:, None] - rows[test][None]).min(axis=1) > 1)
            if train.sum() < 15:
                continue
            cue = gaussian_filter1d(cue_counts[train].mean(axis=0), sigma)
            response = gaussian_filter1d(response_counts[train].mean(axis=0), sigma)
            cue_prediction = np.maximum(cue[target], cfg.rate_floor_hz * cfg.bin_size_s)
            response_prediction = np.stack([np.interp(times[target] - value, times, response)
                                             for value in latency[test]])
            response_prediction = np.maximum(response_prediction, cfg.rate_floor_hz * cfg.bin_size_s)
            actual = observed[test]
            log_gain[test] += (actual * np.log(response_prediction / cue_prediction)
                               - response_prediction + cue_prediction).sum(axis=1)
            scored[test] += 1
    return np.divide(log_gain, scored, out=np.full(len(rows), np.nan), where=scored > 0), scored


def peak_statistics(cue_counts, response_counts, latency, times, cfg, rng):
    number = int(np.ceil(len(latency) / 4))
    order = np.argsort(latency)
    fast, slow = order[:number], order[-number:]
    window = (times >= cfg.peak_window_s[0]) & (times <= cfg.peak_window_s[1])
    selected_times = times[window]
    sigma = cfg.smoothing_s / cfg.bin_size_s
    def peaks(a, b):
        result = []
        for counts in (cue_counts, response_counts):
            profiles = gaussian_filter1d(np.stack([counts[a].mean(axis=0), counts[b].mean(axis=0)]), sigma, axis=1)
            result.extend(selected_times[np.argmax(profiles[:, window], axis=1)])
        return np.asarray(result)
    observed = peaks(fast, slow)
    draws = np.stack([peaks(rng.choice(fast, number, replace=True), rng.choice(slow, number, replace=True))
                      for _ in range(cfg.bootstrap_repeats)])
    separation = np.abs(observed[[1, 3]] - observed[[0, 2]])
    boot_separation = np.abs(draws[:, [1, 3]] - draws[:, [0, 2]])
    reduction = boot_separation[:, 0] - boot_separation[:, 1]
    return dict(fast_trials=number, slow_trials=number,
                fast_latency_s=float(np.median(latency[fast])), slow_latency_s=float(np.median(latency[slow])),
                cue_fast_peak_s=observed[0], cue_slow_peak_s=observed[1],
                choice_fast_peak_s=observed[2], choice_slow_peak_s=observed[3],
                cue_peak_separation_s=separation[0], choice_peak_separation_s=separation[1],
                separation_reduction_s=separation[0] - separation[1],
                reduction_ci_low_s=float(np.quantile(reduction, .025)),
                reduction_ci_high_s=float(np.quantile(reduction, .975))), fast, slow


def run(cfg):
    require_compute()
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    behavior_cfg = OmegaConf.load(resolve(cfg.behavior) / 'config.yaml')
    if OmegaConf.to_container(behavior_cfg.unit_filters) != load_unit_filters():
        raise ValueError('Behavior analysis used different unit filters')
    data = pd.read_csv(resolve(cfg.behavior) / 'independent_trial_scores.csv')
    units = pd.read_csv(resolve(cfg.directions) / 'vertical_units.csv')
    edges = np.arange(round((cfg.template_window_s[1] - cfg.template_window_s[0]) / cfg.bin_size_s) + 1)
    edges = cfg.template_window_s[0] + edges * cfg.bin_size_s
    times = (edges[:-1] + edges[1:]) / 2
    target = (times >= cfg.prediction_window_s[0]) & (times < cfg.prediction_window_s[1])
    prediction_rows, score_rows, peak_rows, audit_rows, examples = [], [], [], [], []
    for recording, recording_units in units.groupby('recording_file'):
        with Recording(resolve(cfg.recording_root) / (recording + '.h5')) as rec:
            _, current_units = selected_units(rec, unit_filters=load_unit_filters())
            current_units = current_units.set_index('global_unit_id')
            trials, _, _ = match_choice_licks(read_trials(rec, 0),
                                            [rec.events('left_lick'), rec.events('right_lick')])
            trials['next_cue_time'] = trials.goCue_start_time.shift(-1)
            for unit in recording_units.itertuples():
                original = data[(data.unit_index == unit.unit_index) & data.condition.isin(['Reward', 'Omission'])]
                chosen = original.merge(trials[['source_trial_row', 'choice_time', 'choice_lick_status',
                                                'choice_lick_time_error_s', 'next_cue_time']],
                                        on='source_trial_row', validate='one_to_one')
                good = chosen.choice_lick_status.eq('matched')
                good &= chosen.choice_time + cfg.template_window_s[1] < chosen.next_cue_time.fillna(np.inf)
                chosen = chosen[good].sort_values('source_trial_row')
                audit_rows.append(dict(unit_index=unit.unit_index, response_trials=len(original),
                                       matched_trials=len(chosen), animal=unit.animal, recording_file=recording))
                if len(chosen) < cfg.minimum_response_trials:
                    continue
                source_row = current_units.loc[unit.global_unit_id, 'source_unit_row']
                start = chosen.goCue_start_time.min() + edges[0]
                end = chosen.choice_time.max() + edges[-1]
                spikes = rec.spikes(source_row, start, end)
                cue_counts = event_counts(spikes, chosen.goCue_start_time.to_numpy(), edges)
                response_counts = event_counts(spikes, chosen.choice_time.to_numpy(), edges)
                latency = (chosen.choice_time - chosen.goCue_start_time).to_numpy()
                rows = chosen.source_trial_row.to_numpy(int)
                gains, repetitions = predict_templates(cue_counts, response_counts, latency, times, rows,
                                                          cfg, cfg.seed + int(unit.animal))
                usable = np.isfinite(gains)
                if usable.sum() != len(gains):
                    raise ValueError('Insufficient training trials for an alignment comparison')
                rng = np.random.default_rng(cfg.seed + unit.unit_index)
                # Trial-block sign flips preserve local dependence; this is a follow-up comparison.
                block_ids = rows // 5
                block_sums = np.array([gains[block_ids == block].sum() for block in np.unique(block_ids)])
                signed = rng.choice([-1, 1], size=(cfg.signflip_repeats, len(block_sums))) @ block_sums
                p = (1 + (np.abs(signed) >= abs(gains.sum())).sum()) / (cfg.signflip_repeats + 1)
                block_sizes = np.array([(block_ids == block).sum() for block in np.unique(block_ids)])
                draws = rng.integers(len(block_sums), size=(cfg.bootstrap_repeats, len(block_sums)))
                boot = block_sums[draws].sum(axis=1) / block_sizes[draws].sum(axis=1)
                total_spikes = cue_counts[:, target].sum()
                prediction_rows.append(dict(unit_index=unit.unit_index, animal=unit.animal,
                    recording_file=recording, label=unit.label, region=unit.ccf_acronym, trials=len(chosen),
                    choice_minus_cue_loglik_per_trial=float(gains.mean()),
                    gain_ci_low=float(np.quantile(boot, .025)), gain_ci_high=float(np.quantile(boot, .975)),
                    gain_bits_per_spike=float(gains.sum() / max(total_spikes, 1) / np.log(2)),
                    signflip_p=p, matched_lick_max_error_s=float(chosen.choice_lick_time_error_s.abs().max())))
                score_rows.extend(dict(unit_index=unit.unit_index, source_trial_row=row, actual_latency_s=rt,
                                       choice_minus_cue_loglik=value, cv_repetitions=int(rep))
                                  for row, rt, value, rep in zip(rows, latency, gains, repetitions))
                if unit.unit_index in cfg.example_units:
                    number = int(np.ceil(len(latency) / 4))
                    order = np.argsort(latency)
                    fast, slow, stats = order[:number], order[-number:], {}
                    if unit.unit_index in cfg.early_peak_units:
                        stats, fast, slow = peak_statistics(cue_counts, response_counts, latency, times, cfg, rng)
                        peak_rows.append(dict(unit_index=unit.unit_index, **stats))
                    examples.append((unit, cue_counts, response_counts, fast, slow, stats))
        print(f'{recording}: alignment comparison complete.', flush=True)
    results = pd.DataFrame(prediction_rows)
    results['q'] = false_discovery_control(results.signflip_p)
    results.to_csv(output / 'alignment_prediction.csv', index=False)
    pd.DataFrame(score_rows).to_csv(output / 'trial_prediction_gains.csv', index=False)
    pd.DataFrame(peak_rows).to_csv(output / 'example_peak_alignment.csv', index=False)
    pd.DataFrame(audit_rows).to_csv(output / 'choice_matching_audit.csv', index=False)
    cfg.unit_filters = load_unit_filters()
    cfg.resolved = dict(units_tested=len(results), tested_response_trials=int(results.trials.sum()),
                        response_event='Recorded chosen-side lick matched uniquely within 10 ms of registered choice',
                        selection='Previously unused assigned test trials in vertical units; responded and known outcome; no later cue in template window',
                        prediction='Training-only mean PSTH with fixed Gaussian smoothing; five-fold five-trial-block CV repeated five times, adjacent-trial guard; identical observed cue-relative 0–1 s spike bins',
                        significance='Two-sided paired sign-flip test of five-trial-block held-out log-likelihood differences; BH across tested units',
                        uncertainty='Bootstrap five-trial blocks for prediction gain; bootstrap trials within fast/slow quartiles for peak separation',
                        limitation='Reuses behavior-association test cohort; exploratory follow-up, not a new independent replication',
                        choice_better=int(((results.q < .05) & (results.choice_minus_cue_loglik_per_trial > 0)).sum()),
                        cue_better=int(((results.q < .05) & (results.choice_minus_cue_loglik_per_trial < 0)).sum()))
    OmegaConf.save(cfg, output / 'config.yaml')
    from src.experiments.responses.dunl_choice_alignment_plot import draw
    draw(examples, results, times, cfg, output)
    print(results[results.unit_index.isin(list(cfg.example_units) + [794])].round(5).to_string(index=False))
    print(pd.DataFrame(peak_rows).round(4).to_string(index=False))
    print(OmegaConf.to_yaml(cfg.resolved))
