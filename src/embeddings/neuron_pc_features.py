"""Observed anatomy, quality, spike statistics, and task responses for PC screening."""
import numpy as np
import pandas as pd

from src.data.recording import Recording
from src.data.task import read_trials


STORED_FEATURES = {
    'Anatomy': ['ccf_ap', 'ccf_dv', 'ccf_ml', 'depth', 'tip_site_rank'],
    'Waveform': ['waveform_duration_ms', 'half_width', 'peak_trough_ratio', 'repolarization_slope',
                 'recovery_slope', 'exp_decay', 'spread', 'num_negative_peaks', 'num_positive_peaks',
                 'velocity_above', 'velocity_below'],
    'Quality': ['amplitude', 'amplitude_median', 'amplitude_cutoff', 'amplitude_cv_median',
                'amplitude_cv_range', 'snr', 'presence_ratio', 'drift_ptp', 'drift_std', 'drift_mad',
                'isi_violations_ratio', 'rp_contamination', 'sliding_rp_violation', 'isolation_distance',
                'd_prime', 'l_ratio', 'nn_hit_rate', 'nn_miss_rate', 'default_qc'],
}


def correlation(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spike_features(spikes, starts):
    """Use the encoder's exact windows; never treat spikes across gaps as adjacent."""
    edges = starts[:, None]+np.arange(801)[None]*.025
    counts = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1)
    per_second = counts.reshape(len(starts), 20, 40).sum(-1)
    per_100ms = counts.reshape(len(starts), 200, 4).sum(-1)
    totals = counts.sum(1)
    rates = totals/20
    mean = rates.mean()
    pieces = [spikes[np.searchsorted(spikes, a):np.searchsorted(spikes, a+20)] for a in starts]
    intervals = [np.diff(p) for p in pieces if len(p) >= 2]
    isi = np.concatenate(intervals) if intervals else np.empty(0)
    local_differences = []
    for d in intervals:
        denominator = d[1:]+d[:-1]
        valid = denominator > 0
        if valid.any():
            local_differences.append(2*abs(np.diff(d))[valid]/denominator[valid])
    relative_time = (starts-starts.mean())/60
    slope = float(relative_time @ (rates-mean)/(relative_time @ relative_time))
    result = dict(sampled_firing_rate_hz=mean, log10_firing_rate=np.log10(mean),
                  median_window_rate_hz=np.median(rates), p95_window_rate_hz=np.quantile(rates,.95),
                  window_rate_cv=rates.std()/mean, silent_window_fraction=np.mean(totals == 0),
                  silent_1s_fraction=np.mean(per_second == 0), silent_25ms_fraction=np.mean(counts == 0),
                  mean_log1p_25ms_count=np.log1p(counts).mean(),
                  relative_rate_trend_per_min=slope/mean,
                  rate_autocorrelation_1s=correlation(per_second[:, :-1], per_second[:, 1:]),
                  rate_autocorrelation_100ms=correlation(per_100ms[:, :-1], per_100ms[:, 1:]))
    for name, count in [('25ms',counts),('100ms',per_100ms),('1s',per_second),('20s',totals)]:
        result[f'fano_{name}'] = np.var(count)/np.mean(count)
    result.update(isi_cv=np.std(isi)/np.mean(isi) if len(isi) >= 10 else np.nan,
                  isi_cv2=np.mean(np.concatenate(local_differences)) if local_differences else np.nan,
                  burst_isi_below_10ms=np.mean(isi < .010) if len(isi) >= 10 else np.nan,
                  refractory_isi_below_2ms=np.mean(isi < .002) if len(isi) >= 10 else np.nan)
    return result, per_second, per_100ms


def valid_event(events, intervals):
    return np.any((events[:, None]-.5 >= intervals[None, :, 0]) &
                  (events[:, None]+1 <= intervals[None, :, 1]), axis=1)


def task_features(spikes, trials, intervals, mean_rate):
    if trials is None:
        return {key: np.nan for key in ['cue_response_hz','reward_response_hz','omission_response_hz',
                                       'reward_minus_omission_hz','left_minus_right_hz','relative_outcome_modulation']}
    valid = trials.animal_response.isin([0,1]).to_numpy() & trials.rewarded.isin([0,1]).to_numpy()
    valid &= trials.auto_waterL.eq(0).to_numpy() & trials.auto_waterR.eq(0).to_numpy()
    valid &= trials.valid_bounds.to_numpy(bool) if 'valid_bounds' in trials else True
    cue = trials.goCue_start_time.to_numpy(float)
    outcome = trials.outcome_time.to_numpy(float)
    valid &= np.isfinite(cue) & np.isfinite(outcome) & (outcome >= cue)

    def modulation(events):
        baseline = (np.searchsorted(spikes, events)-np.searchsorted(spikes, events-.5))/.5
        response = np.searchsorted(spikes, events+1)-np.searchsorted(spikes, events)
        return response-baseline

    cue_valid = valid & valid_event(cue, intervals) & (cue+1 <= trials.stop_time.to_numpy())
    outcome_valid = valid & valid_event(outcome, intervals) & (outcome+1 <= trials.stop_time.to_numpy())
    cue_mod, outcome_mod = modulation(cue), modulation(outcome)
    reward = outcome_valid & trials.rewarded.eq(1).to_numpy()
    omission = outcome_valid & trials.rewarded.eq(0).to_numpy()
    left = outcome_valid & trials.animal_response.eq(0).to_numpy()
    right = outcome_valid & trials.animal_response.eq(1).to_numpy()

    def average(values, mask):
        return float(np.mean(values[mask])) if mask.sum() >= 10 else np.nan

    rewarded, omitted = average(outcome_mod,reward), average(outcome_mod,omission)
    return dict(cue_response_hz=average(cue_mod,cue_valid), reward_response_hz=rewarded,
                omission_response_hz=omitted, reward_minus_omission_hz=rewarded-omitted,
                left_minus_right_hz=average(outcome_mod,left)-average(outcome_mod,right),
                relative_outcome_modulation=(rewarded-omitted)/mean_rate)


def extract(frame, identity_folder, data_root):
    windows = pd.read_csv(identity_folder/'sampled_windows.csv')
    records = []
    families = {feature: family for family, features in STORED_FEATURES.items() for feature in features}
    families.update({key:'Anatomy' for key in ['region','hemisphere','distance_from_midline_um']})
    families.update(cell_type='Cell type', sorting='Quality')
    families.update({key:'Rate level' for key in ['sampled_firing_rate_hz','log10_firing_rate',
                                                'median_window_rate_hz','p95_window_rate_hz','mean_log1p_25ms_count']})
    for recording_id, group in frame.groupby('recording_id', sort=False):
        starts = windows.loc[windows.recording_id.eq(recording_id),'source_start_s'].to_numpy()
        if not len(starts) or (np.diff(starts) < 20-1e-7).any():
            raise ValueError('Expected non-overlapping source-clock sampling windows')
        second_counts, short_counts, unit_records = [], [], []
        with Recording(data_root/f'{recording_id}.h5') as recording:
            metadata = recording.units
            intervals = recording.intervals('behavior',buffer_s=3)
            trials = read_trials(recording, origin=0) if recording.availability['trials'] else None
            for neuron in group.itertuples():
                source = metadata.iloc[int(neuron.source_unit_row)]
                if str(source.id) != str(neuron.id) or source.ccf_acronym != neuron.ccf_acronym:
                    raise ValueError('H5 neuron identity/anatomy does not match the saved PC row')
                spikes = recording.spikes(neuron.source_unit_row)
                record, counts1, counts_short = spike_features(spikes, starts)
                np.testing.assert_allclose(record['sampled_firing_rate_hz'],neuron.sampled_firing_rate_hz,atol=1e-8)
                for key in list(record):
                    families.setdefault(key,'Spike variability')
                record.update(recording_id=recording_id, source_unit_row=neuron.source_unit_row,
                              region=source.ccf_acronym, hemisphere=neuron.hemisphere,
                              cell_type=neuron.label, sorting=source.decoder_label,
                              distance_from_midline_um=abs(source.ccf_ml-5700))
                for fields in STORED_FEATURES.values():
                    for key in fields:
                        value = source.get(key,np.nan)
                        record[key] = float(value) if pd.notna(value) else np.nan
                task = task_features(spikes,trials,intervals,neuron.sampled_firing_rate_hz)
                record.update(task)
                families.update({key:'Task response' for key in task})
                unit_records.append(record)
                second_counts.append(counts1)
                short_counts.append(counts_short)
            for name, count_list in [('1s',second_counts),('100ms',short_counts)]:
                counts = np.stack(count_list).astype(float)
                total = counts.sum(0)
                for index, record in enumerate(unit_records):
                    record[f'population_coupling_{name}'] = correlation(counts[index],total-counts[index])
                families[f'population_coupling_{name}'] = 'Population coupling'
        records.extend(unit_records)
        print(f'Features: {recording_id}, {len(group)} neurons, {len(starts)} matched windows',flush=True)
    features = pd.DataFrame(records).replace([np.inf,-np.inf],np.nan)
    features = frame[['recording_id','source_unit_row']].merge(features,on=['recording_id','source_unit_row'],validate='one_to_one')
    return features, families
