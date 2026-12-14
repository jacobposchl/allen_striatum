"""Prepare session populations for pooled green peak-timing comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units
from .bout_event_correlations import CONDITIONS, average_bouts
from .bout_event_peak_timing import timing_variance_order
from .pooled_bout_peak_timing import pool_peak_times


def prepare(cfg):
    """Match December 10 event eligibility and rank five-trial timing variance."""
    require_compute()
    output = Path(cfg.output)
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    margin = np.ceil(4 * sigma / dt) * dt
    start, stop = float(cfg.response_start_s)-margin, float(cfg.response_stop_s)+margin
    edges = np.linspace(start, stop, round((stop-start)/dt)+1)
    offsets = (edges[:-1]+edges[1:])/2
    search = (offsets >= cfg.response_start_s) & (offsets < cfg.response_stop_s)
    with Recording(cfg.recording) as recording:
        _, units = selected_units(recording, cfg.regions, ['sua', 'mua'])
        if units.empty:
            raise ValueError('No non-noise units in the requested regions')
        trials, _ = audit_trials(recording)
        valid = trials.loc[trials.usable & trials.animal_response.isin([0, 1])]
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        contacts = np.sort(np.r_[recording.events('left_lick'), recording.events('right_lick')])-origin
        starts = np.flatnonzero(np.r_[True, np.diff(contacts) > cfg.bout_gap_s])
        ends = np.r_[starts[1:]-1, len(contacts)-1]
        onsets, endings = contacts[starts], contacts[ends]
        rows = []
        for trial in valid.itertuples():
            for index in np.flatnonzero((onsets >= trial.goCue_start_time) & (onsets < trial.stop_time)):
                onset, offset = onsets[index], endings[index]
                # Match December 10's upstream PSTH/correlation coverage as well as paired peak support.
                upstream = any(onset-1.075 >= a and onset+1.075 <= b and onset-.9 >= a
                               and onset+3.4 <= b and offset+.5 <= b for a, b in bounds)
                paired = all(any(anchor+start >= a and anchor+stop <= b for a, b in bounds)
                             for anchor in [onset, offset])
                if upstream and paired:
                    condition = ('left' if trial.animal_response == 0 else 'right') + ('_reward' if trial.rewarded else '_omission')
                    rows.append(dict(trial_index=int(trial.stored_trial_index), condition=condition,
                                     onset_s=onset, offset_s=offset))
        if not rows:
            raise ValueError('No bouts with complete paired event coverage')
        events = pd.DataFrame(rows).sort_values('onset_s').reset_index(drop=True)
        table = events.groupby('trial_index').agg(onset_s=('onset_s', 'min'), condition=('condition', 'first'),
                                                  bouts=('onset_s', 'size')).reset_index().sort_values('onset_s').reset_index(drop=True)
        mapping = pd.Series(table.index, index=table.trial_index).loc[events.trial_index].to_numpy()
        event_edges = events[['onset_s', 'offset_s']].to_numpy()[..., None]+edges
        rates = np.empty((len(table), len(units), 2, search.sum()), np.float32)
        print(f'{cfg.session_title}: {len(units)} units, {len(table)} trials, {len(events)} bouts', flush=True)
        for index, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row))-origin
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=-1)
            smoothed = gaussian_filter1d(counts/dt, sigma/dt, axis=-1, mode='constant', truncate=4)
            rates[:, index] = average_bouts(smoothed[..., search], mapping, table.bouts.to_numpy())
    counts = [table.condition.eq(condition).sum() for condition in CONDITIONS]
    condition_latency = np.full((4, len(units), max(counts), 2), np.nan)
    for index, condition in enumerate(CONDITIONS):
        selected = table.condition.eq(condition).to_numpy()
        latency, _, _ = pool_peak_times(rates[selected], offsets[search], 5, 3)
        condition_latency[index, :, :counts[index]] = latency
    order, score, _, _ = timing_variance_order(condition_latency)
    (output/'cache').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/'cache/peak_timing.npz', trial_rate_hz=rates, offsets_s=offsets[search],
                        unit_ids=units.id.to_numpy(), event_types=np.array(['onset', 'offset']),
                        trial_index=table.trial_index.to_numpy(), row_order=order)
    table.to_csv(output/'trials.csv', index=False)
    events.to_csv(output/'included_bouts.csv', index=False)
    ordered = units.iloc[order].copy()
    ordered.insert(0, 'row_rank', np.arange(1, len(units)+1))
    ordered['mean_within_condition_timing_variance_s2'] = score[order]
    ordered.to_csv(output/'row_order.csv', index=False)
    cfg.prepared_population = True
    OmegaConf.save(cfg, output/'config.yaml')
    print(f'Trials in minutes 25–45: {table.onset_s.between(25*60,45*60).sum()}', flush=True)
    return output
