"""Recolor saved trial and joint UMAPs using task labels and population rates."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.reconstruction.shared_latent_maps import plot_metadata


def run(source):
    source = Path(source)
    cfg = OmegaConf.load(source/'config.yaml')
    epoch = int(cfg.epochs)
    directory = source/'joint_neuron_latent_maps'
    duration = float(cfg.data.response_stop_s-cfg.data.response_start_s)
    tables = []
    for item in pd.read_csv(source/'recordings.csv', dtype={'session': str}).itertuples():
        trials = pd.read_csv(source/'recordings'/item.session/'trials.csv')
        with np.load(source/'cache'/f'{item.session}.npz') as data:
            counts = data['counts']
            if counts.shape[:2] != (len(trials), item.units):
                raise ValueError('Cached trial/neuron dimensions disagree with metadata')
            rates = counts.sum(axis=(1, 2), dtype=np.float64)/(duration*item.units)
        if not trials.rewarded.isin([0, 1]).all() or not trials.animal_response.isin([0, 1]).all():
            raise ValueError('Unexpected outcome or choice labels')
        frame = trials[['trial_row', 'stored_trial_index', 'condition']].copy()
        frame['session'] = item.session
        frame['animal'] = str(item.recording_id).split('_')[0]
        frame['outcome'] = np.where(trials.rewarded.eq(1), 'Reward', 'Omission')
        frame['choice'] = np.where(trials.animal_response.eq(0), 'Left', 'Right')
        frame['interaction'] = frame.choice+' · '+frame.outcome.str.lower()
        expected = frame.choice.str.lower()+'_'+frame.outcome.str.lower()
        if not expected.equals(frame.condition):
            raise ValueError('Stored condition disagrees with outcome and choice')
        frame['population_rate_hz'] = rates
        tables.append(frame)
    metadata = pd.concat(tables, ignore_index=True)
    keys = ['session', 'trial_row', 'stored_trial_index']
    if metadata.duplicated(keys).any():
        raise ValueError('Duplicate trial metadata')
    trial_path = source/'trial_latent_analysis'/f'epoch_{epoch:03d}'/'trial_coordinates.csv'
    trial = pd.read_csv(trial_path)[keys+['umap_1', 'umap_2']]
    joint = pd.read_csv(directory/'joint_umap_coordinates.csv')
    joint = joint[keys+['unit_id', 'source_unit_row', 'umap_1', 'umap_2']]
    rate_max = float(metadata.population_rate_hz.max())
    categories = [('outcome', 'Outcome'), ('choice', 'Choice'), ('interaction', 'Choice × outcome')]
    for name, coordinates in [('trial', trial), ('joint', joint)]:
        frame = coordinates.merge(metadata, on=keys, how='left', validate='many_to_one', sort=False, indicator=True)
        if not frame['_merge'].eq('both').all() or len(frame) != len(coordinates):
            raise ValueError('Unmatched trial identities when coloring UMAP')
        frame = frame.drop(columns='_merge')
        np.testing.assert_array_equal(frame[['umap_1', 'umap_2']], coordinates[['umap_1', 'umap_2']])
        if not np.isfinite(frame.population_rate_hz).all() or (frame.population_rate_hz < 0).any():
            raise ValueError('Invalid population rates')
        if not frame.groupby(keys).population_rate_hz.nunique().eq(1).all():
            raise ValueError('Population rate differs between neurons from the same trial')
        frame.to_csv(directory/f'{name}_umap_task_coordinates.csv', index=False)
        title = f'{"Trial" if name == "trial" else "Joint neuron–trial"} latents · task and population activity · epoch {epoch}'
        point_note = ('One point per trial: 64D shared trial encoder.' if name == 'trial' else
                      'One point per neuron × trial: 256D features before the final linear layer; 100 sampled trials per neuron.')
        note = (point_note+' Existing UMAP coordinates retained.\n'
                'Interaction: the four choice × outcome conditions. Population rate: mean observed spikes/s across retained CP/ACB neurons,\n'
                f'from {cfg.data.response_start_s:g} to +{cfg.data.response_stop_s:g} s around bout onset. Same logarithmic Hz/neuron color scale in both figures; no retraining or UMAP refitting.')
        plot_metadata(frame, directory/f'{name}_umap_task.png', title, note,
                      'Population firing rate', cfg.seed, categories=categories,
                      rate_field='population_rate_hz', rate_max=rate_max, rate_log=True)
        print(f'Saved {name}: {len(frame):,} points; original coordinates unchanged.', flush=True)
    print(f'Population mean firing rate: {metadata.population_rate_hz.min():.3f}–{rate_max:.3f} Hz/neuron', flush=True)
