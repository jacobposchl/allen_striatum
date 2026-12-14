"""Event timing tests on the selected DUNL cohort, scored against untouched raw test counts."""
import hashlib
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.stats import false_discovery_control

from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import read_trials, match_choice_licks, selected_units
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.dunl_shape_biology import behavioral_labels
from src.experiments.responses.dunl_choice_alignment import event_counts
from src.experiments.responses.dunl_event_timing_model import (
    EARLY_MODELS, FULL_MODELS, design, fit_select_refit, log_likelihood, paired_statistics,
)


COMPARISONS = {
    'early': [('Response vs cue', 'Response', 'Cue', True),
              ('Cue contribution', 'Both', 'Response', False),
              ('Response contribution', 'Both', 'Cue', False),
              ('Early event modulation', 'Both', 'Baseline', False)],
    'full': [('Licking contribution', 'Full', 'No licking', False),
             ('Outcome contribution', 'Full', 'No outcome', False),
             ('Full event modulation', 'Full', 'Baseline', False)],
}


def load_session(recording, units, splits, cfg, edges):
    with Recording(resolve(cfg.recording_root)/(recording+'.h5')) as rec:
        _, current = selected_units(rec, unit_filters=cfg.unit_filters)
        if set(current.global_unit_id) != set(units.global_unit_id):
            raise ValueError('Current unit eligibility differs from the fitted DUNL cohort')
        source_rows = current.set_index('global_unit_id').source_unit_row
        sides = [rec.events('left_lick'), rec.events('right_lick')]
        all_trials = behavioral_labels(read_trials(rec, 0.))
        all_trials, _, _ = match_choice_licks(all_trials, sides)
        all_trials['next_cue'] = all_trials.goCue_start_time.shift(-1)
        trials = splits.merge(all_trials, on='source_trial_row', validate='one_to_one')
        np.testing.assert_allclose(trials.go_cue_s, trials.goCue_start_time)
        eligible = (trials.split.isin(['train', 'validation', 'test']) &
            trials.condition.isin(['Reward', 'Omission']) & trials.choice_lick_status.eq('matched') &
            ((trials.next_cue-trials.goCue_start_time >= cfg.window_s[1]) | trials.next_cue.isna()))
        audit = trials[['source_trial_row', 'split', 'condition', 'choice_lick_status']].copy()
        audit['eligible'] = eligible
        trials = trials[eligible].sort_values('source_trial_row').reset_index(drop=True)
        lick_times, totals, centroids = [], [], []
        for row in trials.itertuples():
            local = []
            for events in sides:
                selected = events[(events > row.choice_time+.01) &
                                  (events < min(row.goCue_start_time+cfg.window_s[1], row.stop_time))]
                local.append(selected-row.goCue_start_time)
            lick_times.append(local)
            combined = np.r_[local[0], local[1]]
            totals.append(len(combined))
            centroids.append(float(combined.mean()) if len(combined) else np.nan)
        trials['later_licks'] = totals
        trials['later_lick_centroid_s'] = centroids
        trials['response_latency_s'] = trials.choice_time-trials.goCue_start_time
        counts = np.stack([event_counts(rec.spikes(int(source_rows.loc[unit.global_unit_id])),
                        trials.goCue_start_time.to_numpy(), edges) for unit in units.itertuples()], axis=-1)
    return trials, lick_times, counts, audit


def run(cfg):
    require_compute()
    if not torch.cuda.is_available():
        raise RuntimeError('This batched event analysis requires CUDA')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    source, output, cache = map(resolve, [cfg.source, cfg.output, cfg.cache])
    output.mkdir(parents=True, exist_ok=True)
    cfg.unit_filters = load_unit_filters()
    source_cfg = OmegaConf.load(source/'config.yaml')
    if OmegaConf.to_container(source_cfg.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Source and current unit filters differ')
    units = pd.read_csv(source/'units.csv')
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('DUNL source units fail current eligibility')
    splits = pd.read_csv(source/'trial_splits.csv')
    model_hash = hashlib.sha256((source/'model.pt').read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(OmegaConf.to_yaml(cfg).encode())
    for path in [source/'units.csv', source/'trial_splits.csv',
                 resolve('src/experiments/responses/dunl_event_timing_model.py'),
                 resolve('src/experiments/responses/dunl_event_timing.py')]:
        fingerprint.update(path.read_bytes())
    for recording in sorted(units.recording_file.unique()):
        path = resolve(cfg.recording_root)/(recording+'.h5')
        fingerprint.update(f'{recording}:{path.stat().st_size}:{path.stat().st_mtime_ns}'.encode())
    fingerprint = fingerprint.hexdigest()
    cache = cache/fingerprint[:16]
    cache.mkdir(parents=True, exist_ok=True)
    edges = np.linspace(*cfg.window_s, round((cfg.window_s[1]-cfg.window_s[0])/cfg.bin_size_s)+1)
    times = (edges[:-1]+edges[1:])/2
    early = (times >= cfg.early_fit_window_s[0]) & (times < cfg.early_fit_window_s[1])
    tests, trial_scores, audits, all_trials, tuning = [], [], [], [], []
    rng = np.random.default_rng(cfg.seed)
    began = time.monotonic()
    for recording, recording_units in units.groupby('recording_file', sort=True):
        recording_units = recording_units.sort_values('unit_index')
        trials, lick_times, counts, audit = load_session(recording, recording_units,
            splits[splits.recording_file.eq(recording)], cfg, edges)
        audit['recording_file'] = recording
        audits.append(audit)
        all_trials.append(trials.assign(recording_file=recording))
        support = trials.split.value_counts()
        print(f'{recording}: {len(recording_units)} units, {support.to_dict()}', flush=True)
        for name, minimum in [('train', cfg.minimum_train_trials), ('validation', cfg.minimum_validation_trials),
                              ('test', cfg.minimum_test_trials)]:
            if support.get(name, 0) < minimum:
                raise ValueError(f'Insufficient {name} support for {recording}')
        test_trials = trials[trials.split.eq('test')]
        ids = recording_units.unit_index.to_numpy()
        trial_table = pd.DataFrame(dict(unit_index=np.tile(ids, len(test_trials)),
            source_trial_row=np.repeat(test_trials.source_trial_row.to_numpy(), len(ids)), recording_file=recording))
        for stage, mask, score_window, models in [
            ('early', early, cfg.early_score_window_s, EARLY_MODELS),
            ('full', np.ones(len(times), bool), cfg.full_score_window_s, FULL_MODELS)]:
            local_times = times[mask]
            path = cache/f'{recording}_{stage}.npz'
            scored = (local_times >= score_window[0]) & (local_times < score_window[1])
            test_counts = counts[trials.split.eq('test')][:, mask]
            if path.exists():
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved['unit_index'], ids)
                    np.testing.assert_array_equal(saved['source_trial_row'], test_trials.source_trial_row)
                    predictions = {name: saved['prediction_'+name] for name in models}
                    np.testing.assert_array_equal(saved['counts'], test_counts)
                chosen = pd.read_csv(path.with_suffix('.csv'))
                tuning.extend(chosen.to_dict('records'))
                print(f'  {stage}: loaded completed predictions.', flush=True)
            else:
                pieces = design(trials, lick_times, local_times, cfg, early=stage == 'early')
                predictions, selected = fit_select_refit(pieces, counts[:, mask], trials.split.to_numpy(),
                    local_times, score_window, models, cfg)
                chosen = pd.DataFrame(selected)
                chosen['unit_index'] = ids[chosen.local_unit]
                chosen['recording_file'], chosen['stage'] = recording, stage
                tuning.extend(chosen.drop(columns='local_unit').to_dict('records'))
                np.savez_compressed(path, **{'prediction_'+name: value for name, value in predictions.items()},
                    counts=test_counts, unit_index=ids, source_trial_row=test_trials.source_trial_row.to_numpy(),
                    times=local_times, fingerprint=fingerprint)
                chosen.drop(columns='local_unit').to_csv(path.with_suffix('.csv'), index=False)
            spikes = test_counts[:, scored].sum(axis=(0, 1))
            trial_table[stage+'_spikes'] = test_counts[:, scored].sum(axis=1).ravel()
            baseline_mse = ((test_counts[:, scored]-predictions['Baseline'][:, scored])**2).mean(axis=(0, 1))
            main = 'Both' if stage == 'early' else 'Full'
            fitted_mse = ((test_counts[:, scored]-predictions[main][:, scored])**2).mean(axis=(0, 1))
            gain_mse = 100*(1-fitted_mse/np.maximum(baseline_mse, 1e-12))
            for comparison, positive, negative, two_sided in COMPARISONS[stage]:
                gains = (log_likelihood(test_counts[:, scored], predictions[positive][:, scored])-
                         log_likelihood(test_counts[:, scored], predictions[negative][:, scored])).sum(axis=1)
                p, interval, n_blocks = paired_statistics(gains, test_trials.source_trial_row.to_numpy(), cfg, rng, two_sided)
                trial_table[comparison] = gains.ravel()
                for index, unit in enumerate(recording_units.itertuples()):
                    tests.append(dict(unit_index=unit.unit_index, comparison=comparison, stage=stage,
                        positive_model=positive, negative_model=negative, trials=len(test_trials), blocks=n_blocks,
                        test_spikes=int(spikes[index]), gain_nats_per_trial=float(gains[:, index].mean()),
                        gain_bits_per_spike=float(gains[:, index].sum()/spikes[index]/np.log(2)) if spikes[index] else np.nan,
                        ci_low=float(interval[0, index]), ci_high=float(interval[1, index]),
                        signflip_p=float(p[index]), event_model_mse_gain_pct=float(gain_mse[index]),
                        response_latency_sd_s=float(test_trials.response_latency_s.std())))
        trial_scores.append(trial_table)
        pd.DataFrame(tests).to_csv(output/'comparison_tests_pending.csv', index=False)
        print(f'Completed {recording}; elapsed {(time.monotonic()-began)/60:.1f} min.', flush=True)
    tests = pd.DataFrame(tests)
    tests['q'] = false_discovery_control(tests.signflip_p)
    tests['positive_supported'] = (tests.q <= cfg.fdr) & (tests.gain_nats_per_trial > 0)
    metadata = units[['unit_index', 'global_unit_id', 'animal', 'recording_file', 'label', 'ccf_acronym', 'decoder_label']]
    tests.merge(metadata, on='unit_index', validate='many_to_one').to_csv(output/'comparison_tests.csv', index=False)
    (output/'comparison_tests_pending.csv').unlink(missing_ok=True)
    rows = []
    for unit in metadata.itertuples():
        part = tests[tests.unit_index.eq(unit.unit_index)].set_index('comparison')
        early_ok = bool(part.loc['Early event modulation', 'positive_supported'])
        full_ok = bool(part.loc['Full event modulation', 'positive_supported'])
        cue = early_ok and bool(part.loc['Cue contribution', 'positive_supported'])
        response = early_ok and bool(part.loc['Response contribution', 'positive_supported'])
        profile = ('Cue + response' if cue and response else 'Cue' if cue else 'Response' if response
                   else 'Timing unresolved' if early_ok else 'No supported early modulation')
        direct = part.loc['Response vs cue']
        preference = ('Response' if direct.gain_nats_per_trial > 0 else 'Cue') if direct.q <= cfg.fdr else 'Unresolved'
        row = dict(unit_index=unit.unit_index, timing_profile=profile, preferred_alignment=preference,
            cue_supported=cue, response_supported=response,
            licking_supported=full_ok and bool(part.loc['Licking contribution', 'positive_supported']),
            outcome_supported=full_ok and bool(part.loc['Outcome contribution', 'positive_supported']))
        for comparison, short in [('Cue contribution', 'cue'), ('Response contribution', 'response'),
            ('Licking contribution', 'licking'), ('Outcome contribution', 'outcome'),
            ('Early event modulation', 'early'), ('Full event modulation', 'full')]:
            row[short+'_bits_per_spike'] = part.loc[comparison, 'gain_bits_per_spike']
            row[short+'_q'] = part.loc[comparison, 'q']
        row['early_mse_gain_pct'] = part.loc['Early event modulation', 'event_model_mse_gain_pct']
        row['full_mse_gain_pct'] = part.loc['Full event modulation', 'event_model_mse_gain_pct']
        rows.append(row)
    profiles = metadata.merge(pd.DataFrame(rows), on='unit_index', validate='one_to_one')
    profiles.to_csv(output/'neuron_profiles.csv', index=False)
    pd.concat(trial_scores, ignore_index=True).to_csv(output/'test_trial_scores.csv', index=False)
    pd.concat(audits, ignore_index=True).to_csv(output/'trial_audit.csv', index=False)
    pd.concat(all_trials, ignore_index=True).to_csv(output/'event_trials.csv', index=False)
    pd.DataFrame(tuning).to_csv(output/'regularization_selection.csv', index=False)
    profiles.groupby(['animal', 'timing_profile']).size().rename('neurons').to_csv(output/'animal_timing_counts.csv')
    cfg.resolved = dict(model_sha256=model_hash, source_fingerprint=source_cfg.resolved.fingerprint,
        fingerprint=fingerprint, cache=str(cache), units=len(units),
        selection='Same DUNL units and original interleaved splits; valid reward/omission trials with uniquely matched chosen-side lick and no subsequent cue inside the window',
        models='Independent neuron Poisson GLMs with choice-specific raised-cosine cue and response templates; separate left/right later-lick kernels; reward contrast and reward x choice temporal effects',
        nuisance='Cubic session progression, choice side, chosen reward probability, log response latency; no trial-wide gain fitted from held-out neural activity',
        validation='Regularization selected per neuron/model on validation raw-count Poisson likelihood; refit train+validation; original test trials untouched during fitting and tuning',
        inference='Paired five-original-trial-block sign flips of held-out likelihood differences; BH over all neuron x comparison tests; two-sided alignment preference, one-sided added contributions; block bootstrap intervals',
        interpretation='Exploratory conditional event associations, not causal attribution; choice lick and recorded outcome coincide; no claim of onset precedence from full-trial DUNL inference',
        dunl_role='Defines cohort and splits; frozen DUNL reconstructions visualize examples; raw-spike event GLMs independently test event timing',
        elapsed_seconds=time.monotonic()-began)
    OmegaConf.save(cfg, output/'config.yaml')
    from src.experiments.responses.dunl_event_timing_plot import draw
    draw(profiles, tests, pd.concat(all_trials, ignore_index=True), cfg)
    print(profiles.timing_profile.value_counts().to_string(), flush=True)
    print('Licking:',profiles.licking_supported.sum(), 'Outcome:',profiles.outcome_supported.sum(), flush=True)
    print('Preferred alignment:',profiles.preferred_alignment.value_counts().to_dict(), flush=True)
