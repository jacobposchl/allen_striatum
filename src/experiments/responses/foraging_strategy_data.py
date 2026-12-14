"""All-task-trial cohort and contiguous train sequences for strategy comparisons."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import read_trials, selected_units
from src.data.unit_filters import load_unit_filters


def load_trials(cfg):
    filters = load_unit_filters()
    if OmegaConf.load(resolve(cfg.cohort_config)).unit_filters != filters:
        raise ValueError('Historical neural cohort has different unit eligibility')
    units = pd.read_csv(resolve(cfg.cohort))
    tables, audits = [], []
    for recording, cohort in units.groupby('recording_file', sort=True):
        with Recording(resolve(cfg.recording_root) / (recording + '.h5')) as rec:
            _, selected = selected_units(rec, unit_filters=filters)
            if set(selected.global_unit_id) != set(cohort.global_unit_id):
                raise ValueError(f'Unit cohort changed: {recording}')
            trials = read_trials(rec, 0).reset_index(drop=True)
            responded = trials.animal_response.isin([0, 1])
            valid = (trials.animal_response.isin([0, 1, 2]) & trials.rewarded.isin([0, 1])
                     & trials.auto_waterL.eq(0) & trials.auto_waterR.eq(0)
                     & trials.goCue_start_time.ge(trials.start_time)
                     & trials.goCue_start_time.lt(trials.stop_time))
            valid &= ~responded | (trials.outcome_time.ge(trials.goCue_start_time)
                                  & trials.outcome_time.lt(trials.stop_time))
            if 'outcome_precedes_cue' in trials:
                valid &= ~trials.outcome_precedes_cue.astype(bool)
            if rec.opto_start is not None:
                valid &= trials.stop_time < rec.opto_start
            # Original rows, including exclusions, determine block identity and session time.
            trials['progress'] = trials.stored_trial_index / max(len(trials) - 1, 1)
            trials['block'] = trials.stored_trial_index // cfg.block_trials
            trials['fold'] = trials.block % cfg.outer_folds
            trials['recording_file'] = recording
            trials['animal'] = int(cohort.animal.iloc[0])
            trials['choice'] = trials.animal_response.astype(int)
            trials['reward'] = np.where(responded, trials.rewarded, 0).astype(int)
            audits.append(dict(recording_file=recording, animal=int(cohort.animal.iloc[0]),
                               total_trials=len(trials), included_trials=int(valid.sum()),
                               no_response_trials=int((valid & ~responded).sum()), units=len(selected)))
            columns = ['recording_file', 'animal', 'source_trial_row', 'stored_trial_index',
                       'goCue_start_time', 'progress', 'block', 'fold', 'choice', 'reward',
                       'reward_probabilityL', 'reward_probabilityR']
            tables.append(trials.loc[valid, columns])
    return pd.concat(tables, ignore_index=True), pd.DataFrame(audits), filters


def sequences(table, mask=None):
    """Reset at recording boundaries, excluded source trials, and every held-out gap."""
    selected = np.ones(len(table), bool) if mask is None else np.asarray(mask, bool)
    indices = np.flatnonzero(selected)
    if not len(indices):
        raise ValueError('Empty training selection')
    frame = table.iloc[indices]
    boundary = ((frame.recording_file.to_numpy()[1:] != frame.recording_file.to_numpy()[:-1])
                | (np.diff(frame.source_trial_row.to_numpy()) != 1))
    runs = np.split(indices, np.flatnonzero(boundary) + 1)
    data = [(table.choice.to_numpy(int)[idx], table.reward.to_numpy(int)[idx]) for idx in runs]
    return data, runs

