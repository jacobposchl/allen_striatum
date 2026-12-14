"""Full-recording histories and observed-context summaries for sequence readouts."""
from itertools import product

import numpy as np
import pandas as pd

from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.reconstruction.task_latent_predictor import FEATURES

HISTORY_FEATURES = ['lag2_choice', 'lag2_outcome', 'lag2_response',
                    'current_previous_choice', 'current_lag2_choice',
                    'previous_lag2_choice', 'three_choice_interaction']
SEQUENCE_FEATURES = FEATURES + HISTORY_FEATURES
NODES = [''.join(x) for depth in [1, 2, 3] for x in product('LR', repeat=depth)]


def history_table(full):
    """Retain missing/nonresponse histories rather than joining across excluded trials."""
    out = pd.DataFrame(index=full.index)
    choice = full.animal_response
    valid = full.usable & choice.isin([0, 1])
    consecutive = full.source_trial_row.diff().eq(1)
    lag2_valid = valid.shift(2, fill_value=False) & consecutive & consecutive.shift(1, fill_value=False)
    out['lag2_choice'] = np.where(lag2_valid, 2*choice.shift(2)-1, 0)
    out['lag2_outcome'] = np.where(lag2_valid, 2*full.rewarded.shift(2)-1, 0)
    out['lag2_response'] = lag2_valid.astype(float)
    for depth in [1, 2, 3]:
        good = valid.copy()
        for lag in range(1, depth):
            good &= valid.shift(lag, fill_value=False) & consecutive.shift(lag-1, fill_value=False)
        labels = pd.Series('', index=full.index)
        for lag in reversed(range(depth)):
            labels += choice.shift(lag).map({0: 'L', 1: 'R'}).fillna('?')
        out[f'path{depth}'] = labels.where(good, '')
    return out


def load_histories(source, predictor):
    trials = pd.read_csv(predictor/'trial_features_and_splits.csv')
    parts = []
    for item in pd.read_csv(source/'recordings.csv').itertuples():
        with Recording(item.source_path) as recording:
            full, _ = audit_trials(recording, allow_no_opto=True)
        selected = trials.loc[trials.session.eq(item.session)].copy()
        rows = selected.stored_trial_index.to_numpy()
        np.testing.assert_allclose(full.animal_response.to_numpy()[rows]-.5, selected.right_choice)
        np.testing.assert_allclose(full.previous_right.to_numpy()[rows]-full.previous_left.to_numpy()[rows], selected.previous_choice)
        histories = history_table(full).iloc[rows].reset_index(drop=True)
        selected = pd.concat([selected.reset_index(drop=True), histories], axis=1)
        current = 2*selected.right_choice
        selected['current_previous_choice'] = current*selected.previous_choice
        selected['current_lag2_choice'] = current*selected.lag2_choice
        selected['previous_lag2_choice'] = selected.previous_choice*selected.lag2_choice
        selected['three_choice_interaction'] = current*selected.previous_choice*selected.lag2_choice
        # For sequence validation require every constituent trial in the same block/split.
        membership = dict(zip(rows, zip(selected.time_block, selected.split)))
        selected['sequence_same_block'] = [
            all(membership.get(int(row)-lag) == membership.get(int(row)) for lag in [1, 2])
            for row in rows]
        parts.append(selected)
    result = pd.concat(parts, ignore_index=True)
    if not np.isfinite(result[SEQUENCE_FEATURES].to_numpy()).all():
        raise ValueError('Nonfinite sequence features')
    return result


def context_design(trials, features, cfg):
    """Average observed fitting contexts equally across supporting sessions."""
    fitting = trials.loc[trials.split.ne('test')]
    contexts, coverage = [], []
    for node in NODES:
        selected = fitting.loc[fitting[f'path{len(node)}'].eq(node)]
        counts = selected.groupby('session').size()
        supported = counts.index[counts >= cfg.minimum_context_trials]
        rows = selected.loc[selected.session.isin(supported)]
        if len(supported) < cfg.minimum_context_sessions:
            raise ValueError(f'Insufficient observed support for {node}: {counts.to_dict()}')
        contexts.append(rows.groupby('session')[features].mean().mean().to_numpy())
        for session, group in trials.groupby('session'):
            matches = group[f'path{len(node)}'].eq(node)
            coverage.append(dict(node=node, depth=len(node), session=session,
                                 fitting_trials=int((matches & group.split.ne('test')).sum()),
                                 test_trials=int((matches & group.split.eq('test')).sum()),
                                 used_in_context=session in supported))
    return np.stack(contexts), pd.DataFrame(coverage)


def pair_responses(source, frame, nuisance, decoder):
    response = np.empty((len(frame), decoder.shape[0]), np.float32)
    coefficients = nuisance['coefficients'] @ decoder.T
    for session, rows in frame.groupby('session', sort=False).indices.items():
        selected = frame.iloc[rows]
        units = pd.read_csv(source/'recordings'/session/'units.csv')
        unit = pd.Index(units.id).get_indexer(selected.unit_id)
        if (unit < 0).any(): raise ValueError('Unknown unit')
        trial = selected.trial_row.to_numpy()
        with np.load(source/'cache'/f'{session}.npz') as data:
            counts = data['counts'][trial, unit].astype(float)
            target = (counts.reshape(len(rows), -1, 5).sum(-1)/.1-data['baseline_hz'][trial, unit, None])/data['scale_hz'][unit, None]
        np.testing.assert_allclose(counts.sum(-1)/3.5, selected.firing_rate_hz, rtol=1e-6)
        correction = coefficients[nuisance['session_levels'].index(session)] + nuisance['spline'].transform(np.log1p(selected.firing_rate_hz.to_numpy())[:, None]) @ coefficients[len(nuisance['session_levels']):]
        response[rows] = target-correction
    return response
