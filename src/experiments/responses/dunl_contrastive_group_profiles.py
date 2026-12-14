"""Audited physiology, event-model associations, and held-out raw response profiles."""
import hashlib

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.tuning.cell_type_waveform_distributions import harmonize_waveform_features


EVENTS = ['cue', 'response', 'licking', 'outcome']
PHYSIOLOGY = ['session_mean_hz', 'nontrial_hz', 'precue_test_hz', 'test_rate_hz',
    'isi_cv2', 'conditional_count_fano', 'trough_to_peak_ms', 'trough_half_width_ms',
    'peak_trough_magnitude_ratio', 'amplitude_uv', 'ipsi_minus_contra_hz', 'reward_minus_omission_hz']


def conditional_fano(counts, conditions):
    """Within-condition residual sum of squares relative to its Poisson expectation."""
    residual_sum = np.zeros(counts.shape[1], dtype=float)
    expected_sum = np.zeros(counts.shape[1], dtype=float)
    for condition in np.unique(conditions):
        values = counts[conditions == condition]
        if len(values) < 2:
            continue
        residual_sum += np.square(values-values.mean(0)).sum(0)
        expected_sum += (len(values)-1)*values.mean(0)
    return np.divide(residual_sum, expected_sum, out=np.full_like(expected_sum, np.nan), where=expected_sum > 0)


def load_profiles(cfg):
    source = resolve(cfg.source)
    parent = OmegaConf.load(source/'config.yaml')
    event_cfg = OmegaConf.load(resolve(cfg.event_source)/'config.yaml')
    firing_cfg = OmegaConf.load(resolve(cfg.firing_source)/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    for name, stored in [('encoder', parent), ('event tuning', event_cfg), ('firing statistics', firing_cfg)]:
        resolved = load_unit_filters(stored.unit_filters)
        if name == 'firing statistics':
            resolved.regions = firing_cfg.regions
        if OmegaConf.to_container(resolved) != OmegaConf.to_container(cfg.unit_filters):
            raise ValueError(f'{name} eligibility differs from current unit filters')
    if event_cfg.resolved.model_sha256 != parent.resolved.model_sha256:
        raise ValueError('Event tests and embeddings refer to different DUNL models')
    units = pd.read_csv(source/'units.csv').sort_values('unit_index').reset_index(drop=True)
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('Source units fail current eligibility')
    np.testing.assert_array_equal(units.unit_index, np.arange(len(units)))
    assignments = pd.read_csv(resolve(cfg.assignments))
    assignments = assignments[assignments.epoch.eq(cfg.epoch)].sort_values('unit_index')
    np.testing.assert_array_equal(assignments.global_unit_id, units.global_unit_id)
    np.testing.assert_array_equal(assignments.unit_index, units.unit_index)
    units['group'] = assignments.matched_cluster.to_numpy()
    wave_cfg = OmegaConf.load(resolve(cfg.waveform_config))
    waveform = harmonize_waveform_features(units, wave_cfg.feature_sources)
    waveform['peak_trough_magnitude_ratio'] = waveform.peak_trough_signed_ratio.abs()
    frame = units[['unit_index', 'global_unit_id', 'animal', 'recording_file', 'brain_region',
        'label', 'decoder_label', 'group']].join(waveform)
    firing = pd.read_csv(resolve(cfg.firing_source)/'unit_firing_metrics.csv')
    events = pd.read_csv(resolve(cfg.event_source)/'neuron_profiles.csv')
    if set(firing.global_unit_id) != set(units.global_unit_id) or set(events.global_unit_id) != set(units.global_unit_id):
        raise ValueError('Physiology, event tests, and embeddings must contain the same unit cohort')
    firing = firing.set_index('global_unit_id').loc[units.global_unit_id]
    events = events.set_index('global_unit_id').loc[units.global_unit_id]
    for values, record_column, region_column, sorting_column in [
            (firing, 'recording', 'region', 'sorting'),
            (events, 'recording_file', 'ccf_acronym', 'decoder_label')]:
        for source_column, target_column in [(record_column, 'recording_file'), (region_column, 'brain_region'),
                (sorting_column, 'decoder_label'), ('label', 'label')]:
            np.testing.assert_array_equal(values[source_column], units[target_column])
    for key in ['session_mean_hz', 'nontrial_hz', 'trial_hz', 'isi_cv2',
            'ipsi_minus_contra_hz', 'reward_minus_omission_hz', 'behavior_seconds']:
        frame[key] = firing[key].to_numpy()
    for key in ['timing_profile', 'preferred_alignment']+[e+s for e in EVENTS for s in
            ['_supported', '_bits_per_spike', '_q']]:
        frame[key] = events[key].to_numpy()
    if any(frame[e+'_supported'].dtype != bool for e in EVENTS):
        raise ValueError('Event support flags must be booleans')

    times = cfg.window_s[0]+(np.arange(110)+.5)*cfg.bin_size_s
    pre = (times >= cfg.precue_window_s[0]) & (times < cfg.precue_window_s[1])
    post = (times >= cfg.count_window_s[0]) & (times < cfg.count_window_s[1])
    curves = np.full((len(units), 4, len(times)), np.nan)
    support, test_counts = [], np.zeros((len(units), 4), int)
    stored_support = pd.read_csv(resolve(cfg.firing_source)/'session_support.csv').set_index('recording')
    cache = resolve(parent.resolved.feature_cache)
    for recording, group in units.groupby('recording_file', sort=False):
        group = group.sort_values('unit_index')
        ids = group.unit_index.to_numpy()
        with Recording(resolve(parent.recording_root)/(recording+'.h5')) as rec:
            if rec.identity != stored_support.loc[recording, 'source_identity']:
                raise ValueError(f'Recording changed since physiology extraction: {recording}')
            _, current = selected_units(rec, unit_filters=cfg.unit_filters)
            if set(current.global_unit_id) != set(group.global_unit_id):
                raise ValueError('Current recording eligibility differs from the embedding cohort')
            current = current.set_index('global_unit_id').loc[group.global_unit_id]
            current_wave = harmonize_waveform_features(current, wave_cfg.feature_sources)
            for name in wave_cfg.feature_sources:
                np.testing.assert_allclose(current_wave[name], frame.loc[ids, name], equal_nan=True)
            source_identity = rec.identity
        trials = pd.read_csv(cache/(recording+'.csv'))
        expected_conditions = (trials.condition.eq('Reward').astype(int)*2+trials.animal_response).to_numpy(int)
        np.testing.assert_array_equal(trials.condition_id, expected_conditions)
        test = trials.split.eq('test').to_numpy()
        with np.load(cache/(recording+'.npz')) as saved:
            if str(saved['fingerprint']) != parent.resolved.feature_fingerprint:
                raise ValueError('Frozen feature cache fingerprint changed')
            np.testing.assert_array_equal(saved['unit_index'], ids)
            counts = saved['counts'][test].astype(float)
        conditions = trials.loc[test, 'condition_id'].to_numpy(int)
        if len(counts) != len(conditions) or counts.shape[1:] != (len(ids), len(times)):
            raise ValueError('Raw test counts do not align with trial and unit identities')
        frame.loc[ids, 'precue_test_hz'] = counts[:, :, pre].mean((0, 2))/cfg.bin_size_s
        frame.loc[ids, 'test_rate_hz'] = counts[:, :, post].mean((0, 2))/cfg.bin_size_s
        frame.loc[ids, 'conditional_count_fano'] = conditional_fano(counts[:, :, post].sum(2), conditions)
        for condition in range(4):
            take = conditions == condition
            if take.sum() < 1:
                raise ValueError(f'Missing test condition support: {recording}, {condition}')
            curves[ids, condition] = counts[take].mean(0)/cfg.bin_size_s
            test_counts[ids, condition] = take.sum()
        support.append(dict(recording_file=recording, source_identity=source_identity,
            units=len(ids), test_trials=int(test.sum()), **{f'condition_{c}_trials': int((conditions == c).sum()) for c in range(4)}))
        print(f'Validated and profiled {recording}: {len(ids)} units, {test.sum()} test trials', flush=True)
    if not np.isfinite(curves).all():
        raise ValueError('Missing response curves')
    frame[[f'test_condition_{c}_trials' for c in range(4)]] = test_counts
    cfg.waveform_feature_sources = wave_cfg.feature_sources
    cfg.resolved = dict(units=len(units), groups=sorted(frame.group.unique().tolist()),
        source_fingerprint=parent.resolved.feature_fingerprint,
        assignment_sha256=hashlib.sha256(resolve(cfg.assignments).read_bytes()).hexdigest(),
        event_test_fingerprint=event_cfg.resolved.fingerprint,
        physiology='Behavior-only rate and ISI CV2 from audited source timestamps; canonical waveform scalars harmonized using existing feature mappings',
        trial_count_variability='Within-choice/outcome-condition residual count sum of squares divided by sum((condition trial count−1)*condition mean count), 0–5 s test counts; singleton conditions contribute no variance estimate; no correction for within-session drift',
        responses='Original held-out responded-trial spikes; equal weight per neuron; four conditions kept separate',
        tuning='Previously fitted independent Poisson GLMs scored on original test trials; global neuron-by-comparison BH FDR <=0.05 and supported parent model',
        event_model_nuisance=event_cfg.resolved.nuisance,
        cue_response_limitation='Response denotes the chosen lick; recorded action and outcome timing coincide',
        raw_reward_contrast='All audited trials, 0.05–1.05 s after outcome; raw reward minus omission rate, without adjustment for licking or choice',
        raw_choice_contrast='All audited trials, −0.55 to −0.05 s before action; raw ipsilateral minus contralateral rate',
        scope='Exploratory descriptive profiles of fixed activity-derived clusters; no new group-level significance tests; existing test data have been inspected',
        single_unit_overlay='SUA subset median with group labels retained from the full cohort; no filtering or reclustering')
    return frame, curves, times, pd.DataFrame(support)


def summarize(frame):
    metrics = PHYSIOLOGY+[e+'_bits_per_spike' for e in EVENTS]
    rows, overview, by_recording = [], [], []
    for group, part in frame.groupby('group'):
        entry = dict(group=int(group), units=len(part), sua=int(part.decoder_label.eq('sua').sum()),
            animals=part.animal.nunique(), recordings=part.recording_file.nunique())
        for metric in metrics:
            for scope, selected in [('All', part), ('SUA', part[part.decoder_label.eq('sua')])]:
                values = selected[metric].replace([np.inf, -np.inf], np.nan).dropna()
                rows.append(dict(group=int(group), scope=scope, feature=metric, units=len(values),
                    median=values.median(), q25=values.quantile(.25), q75=values.quantile(.75)))
                if scope == 'All':
                    entry[metric+'_median'] = values.median()
        for event in EVENTS:
            entry[event+'_supported'] = int(part[event+'_supported'].sum())
            entry[event+'_percent'] = part[event+'_supported'].mean()*100
        overview.append(entry)
    for (recording, group), part in frame.groupby(['recording_file', 'group']):
        by_recording.append(dict(recording_file=recording, animal=part.animal.iloc[0], group=int(group), units=len(part),
            **{name+'_median': part[name].median() for name in metrics},
            **{event+'_percent': part[event+'_supported'].mean()*100 for event in EVENTS}))
    return pd.DataFrame(rows), pd.DataFrame(overview), pd.DataFrame(by_recording)


def run(cfg):
    output = resolve(cfg.output)
    frame, curves, times, support = load_profiles(cfg)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output/'unit_profiles.csv', index=False)
    support.to_csv(output/'source_support.csv', index=False)
    summary, overview, by_recording = summarize(frame)
    summary.to_csv(output/'feature_summary.csv', index=False)
    overview.to_csv(output/'group_summary.csv', index=False)
    by_recording.to_csv(output/'recording_group_summary.csv', index=False)
    table = pd.DataFrame(curves.reshape(-1, len(times)), columns=[f'{t:.3f}' for t in times])
    table.insert(0, 'condition_id', np.tile(np.arange(4), len(frame)))
    table.insert(0, 'unit_index', np.repeat(frame.unit_index.to_numpy(), 4))
    table.to_csv(output/'raw_test_response_hz.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    from src.experiments.responses.dunl_contrastive_group_profiles_plot import plot_results
    smooth = gaussian_filter1d(curves, cfg.curve_smoothing_s/cfg.bin_size_s, axis=-1)
    plot_results(frame, smooth, times, overview, cfg)
    print(overview[['group', 'units', 'session_mean_hz_median', 'trough_to_peak_ms_median',
        'isi_cv2_median']+[e+'_percent' for e in EVENTS]].round(3).to_string(index=False), flush=True)
    print(f'Finished group profiles: {output}', flush=True)
