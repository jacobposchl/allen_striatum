"""Offline neuron browser comparing trial baselines and response-vector correlations."""
import base64
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.io import resolve
from src.data.recording import Recording


def build(cfg):
    source = resolve(cfg.source)
    original = resolve(cfg.original)
    trials = pd.read_csv(original/'trials.csv')
    units = pd.read_csv(source/'units.csv')
    events = pd.read_csv(source/'psth_bout_events.csv')
    edges = np.linspace(-2, 3, 101)
    times = (edges[:-1]+edges[1:])/2
    baseline_bins = times < -.5
    response_bins = times >= -.5
    with Recording(cfg.recording) as recording:
        metadata = recording.units.set_index('id').loc[units.id]
        np.testing.assert_allclose(units.drift_ptp, metadata.drift_ptp, equal_nan=True)
        units = units.loc[np.isfinite(metadata.drift_ptp.to_numpy())].copy()
        origin = float(recording.info['origin_s'])
        covered = np.zeros(len(events), dtype=bool)
        for low, high in recording.intervals('behavior')-origin:
            covered |= (events.onset_s-2 >= low) & (events.onset_s+3 <= high)
        events = events.loc[covered].copy()
        indices = pd.Index(trials.trial_index).get_indexer(events.trial_index)
        if (indices < 0).any():
            raise ValueError('Bout selection differs from original trial selection')
        np.testing.assert_array_equal(np.bincount(indices), trials.bouts)
        np.testing.assert_array_equal(events.condition, trials.condition.iloc[indices])
        blocks = []
        for unit in units.itertuples():
            spikes = recording.spikes(int(unit.source_unit_row))-origin
            counts = np.diff(np.searchsorted(spikes, events.onset_s.to_numpy()[:,None]+edges), axis=1)
            rates = np.zeros((len(trials), 100))
            np.add.at(rates, indices, counts)
            rates /= trials.bouts.to_numpy()[:,None]*.05
            baseline = rates[:,baseline_bins].mean(axis=1)
            responses = rates[:,response_bins]-baseline[:,None]
            blocks.append(np.column_stack([baseline,responses]))
    data = np.stack(blocks)
    # Rebinning must reproduce the original 100-ms calculation exactly.
    with np.load(original/'cache/response_change.npz') as old:
        lookup = pd.Index(old['unit_ids']).get_indexer(units.id)
        np.testing.assert_allclose(data[:,:,0].T, old['baseline_hz'][:,lookup], atol=1e-9)
        rebinned = data[:,:,1:].reshape(len(units),len(trials),35,2).mean(axis=-1)
        np.testing.assert_allclose(rebinned.transpose(1,0,2), old['baseline_relative_response_hz'][:,lookup], atol=1e-9)
    payload = dict(neurons=[dict(id=int(u.id),region=u.ccf_acronym,label=u.label,
                                sorting=u.decoder_label) for u in units.itertuples()],
                   trials=[dict(id=int(t.trial_index),condition=t.condition,minute=float(t.onset_s/60))
                           for t in trials.itertuples()],
                   data=base64.b64encode(data.astype('<f4').tobytes()).decode('ascii'))
    template = Path(__file__).with_suffix('.html').read_text()
    html = template.replace('__DATA__',json.dumps(payload,separators=(',',':')))
    output = resolve(cfg.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(html)
    print(f'{output}\n{len(units)} neurons, {len(trials)} trials, 70 response bins; {output.stat().st_size/1e6:.1f} MB')
    print('Validated baseline and rebinned responses against the original cached figure.')
