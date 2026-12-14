"""Build a standalone population-to-neuron response explorer."""
import base64
import gzip
import json
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.single_unit_bout_evolution import CONDITIONS, bout_end_summary


def cosine_response_change(responses, rolling_trials, reference_trials):
    """Compare full centered window means to the early mean within one condition.

    Input axes are trial, neuron, time bin; responses are baseline-subtracted.
    Output omits incomplete edge windows. Zero-norm vectors have undefined distance.
    """
    responses = np.asarray(responses,dtype=float)
    if responses.ndim != 3 or not np.isfinite(responses).all():
        raise ValueError('Expected finite trial-by-neuron-by-time responses')
    if rolling_trials < 1 or rolling_trials % 2 != 1 or reference_trials < 1:
        raise ValueError('Require an odd positive rolling window and positive reference count')
    if len(responses) < max(rolling_trials,reference_trials):
        raise ValueError('Insufficient trials for the rolling window or early reference')
    reference = responses[:reference_trials].mean(axis=0)
    rolling = np.stack([responses[i:i+rolling_trials].mean(axis=0)
                        for i in range(len(responses)-rolling_trials+1)])
    reference_norm = np.linalg.norm(reference,axis=-1,keepdims=True)
    rolling_norm = np.linalg.norm(rolling,axis=-1,keepdims=True)
    reference = np.divide(reference,reference_norm,out=np.full_like(reference,np.nan),
                          where=reference_norm>0)
    rolling = np.divide(rolling,rolling_norm,out=np.full_like(rolling,np.nan),
                        where=rolling_norm>0)
    return np.clip(1-np.sum(rolling*reference,axis=-1),0,2)


def build(cfg):
    source = resolve(cfg.source)
    settings = OmegaConf.load(source/'config.yaml')
    if settings.bin_size_s != .1 or settings.response_start_s != -.5 or settings.response_stop_s != 3:
        raise ValueError('Explorer expects 100-ms bins over −0.5 to +3 s')
    if settings.baseline_start_s != -2 or settings.baseline_stop_s != -.5:
        raise ValueError('Explorer expects a −2 to −0.5 s baseline before bout onset')
    trials = pd.read_csv(source/'trials.csv')
    units = pd.read_csv(source/'neuron_scales.csv')
    with np.load(source/'cache/response_change.npz') as cache:
        np.testing.assert_array_equal(cache['unit_ids'],units.id)
        responses = cache['baseline_relative_response_hz']
    with Recording(settings.recording) as recording:
        metadata = recording.units.set_index('id').loc[units.id]
    keep = np.isfinite(metadata.drift_ptp.to_numpy())
    if not keep.any():
        raise ValueError('No neurons with finite drift_ptp remain')
    total_units = len(units)
    units = units.loc[keep].reset_index(drop=True)
    responses = responses[:,keep]
    rows = np.argsort(-metadata.drift_ptp.to_numpy()[keep],kind='stable')
    ordered_ids = units.id.iloc[rows].astype(int).tolist()
    offset_cfg = OmegaConf.merge(settings,{'smooth_sigma_s':0.,'bout_end_rolling_trials':20})
    _,ends = bout_end_summary(offset_cfg)
    panels = []
    averaged = []
    rolling_trials,reference_trials = int(settings.rolling_trials),int(settings.reference_trials)
    half = rolling_trials//2
    distance_cmap = plt.get_cmap('viridis').with_extremes(bad='#d9d9d9')
    for condition in CONDITIONS:
        indices = np.flatnonzero(trials.condition.eq(condition))
        changes = cosine_response_change(responses[indices],rolling_trials,reference_trials)
        values = responses[indices]
        rolled = np.stack([values[max(0,i-half):min(len(values),i+half+1)].mean(axis=0)
                           for i in range(len(values))])
        averaged.append(rolled.transpose(1,0,2))
        raster = BytesIO()
        plt.imsave(raster,changes[:,rows].T,format='png',
                   cmap=distance_cmap,vmin=0,vmax=2)
        condition_ends = ends.loc[ends.condition.eq(condition)].sort_values('condition_trial')
        np.testing.assert_array_equal(condition_ends.condition_trial,np.arange(1,len(indices)+1))
        panels.append({'image':base64.b64encode(raster.getvalue()).decode('ascii'),
            'condition':condition,'label':condition.replace('_',' · ').title(),
            'ids':ordered_ids,'trials':len(indices),
            'meanOffset':float(condition_ends.trial_duration_s.mean()),
            'rollingOffsets':condition_ends.mean_duration_s.tolist()})
    all_responses = np.concatenate(averaged,axis=1).astype('<f4')
    records = []
    for i,unit in enumerate(units.itertuples()):
        label = str(unit.label)
        tag = label if label in ('D1','D2') else 'untagged'
        if unit.ccf_acronym not in ('CP','ACB'):
            raise ValueError('Unexpected anatomical region')
        packed = base64.b64encode(gzip.compress(all_responses[i].tobytes(),mtime=0)).decode('ascii')
        records.append({'id':int(unit.id),'region':unit.ccf_acronym,'tag':tag,
                        'colorLimitHz':max(float(np.abs(all_responses[i]).max()),1.),
                        'responses':packed})
    payload = {'panels':panels,'neurons':records,'bins':35,
               'rollingTrials':rolling_trials,'referenceTrials':reference_trials,
               'offsetRollingTrials':int(offset_cfg.bout_end_rolling_trials),
               'distanceColors':distance_cmap(np.linspace(0,1,256),bytes=True)[:,:3].tolist()}
    encoded = json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    template = Path(__file__).with_name('bout_response_explorer.html').read_text()
    html = template.replace('__DATA__',encoded)
    output = resolve(cfg.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(html)
    print(f'{output}\nFinite drift_ptp: retained {len(units)}/{total_units} neurons; '
          f'excluded {total_units-len(units)}; '
          f'{output.stat().st_size/1e6:.2f} MB; all assets embedded',flush=True)
    return output
