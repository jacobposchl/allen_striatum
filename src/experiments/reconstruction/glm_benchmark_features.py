"""Observed behavioral and masked neural predictors for trial reconstruction GLMs."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.data.recording import Recording
from src.experiments.tuning.trial_event_glm import temporal_basis


def behavioral_signals(data, cfg):
    source = Path(cfg.source)
    inventory = pd.read_csv(source / 'recordings.csv')
    path = Path(inventory.iloc[0].source_path)
    trials = data['trials']
    edges = np.arange(36) * .1 - .5
    absolute_edges = trials.onset_s.to_numpy()[:, None] + edges
    centers = (absolute_edges[:, :-1] + absolute_edges[:, 1:]) / 2
    with Recording(path) as recording:
        if recording.identity != inventory.iloc[0].source_identity:
            raise ValueError('Behavioral recording provenance does not match cached spikes')
        origin = float(recording.info['origin_s'])
        times, speed = recording.signal('speed', domain='behavior')
        times = times - origin
        speed = np.abs(np.asarray(speed).reshape(-1))
        if not np.isfinite(speed).all() or centers.min() < times[0] or centers.max() > times[-1]:
            raise ValueError('Running speed does not cover all response bins')
        running = np.interp(centers, times, speed)
        licks = []
        for side in ('left', 'right'):
            contacts = recording.events(side + '_lick') - origin
            licks.append(np.diff(np.searchsorted(contacts, absolute_edges), axis=-1) / .1)
    return dict(running=running, lick_left=licks[0], lick_right=licks[1])


def base_features(data, signals, count, cfg, behavioral):
    trials = data['trials']
    time = np.arange(35) * .1 - .45
    basis = temporal_basis(time, -.5, 3., count).astype(np.float32)
    onset = trials.onset_s.to_numpy()
    T = len(trials)
    if behavioral:
        condition = pd.Categorical(trials.condition,
            categories=['left_reward', 'right_reward', 'left_omission', 'right_omission']).codes
        pieces, event_pieces = [], []
        for event in ('goCue_start_time', 'onset_s', 'offset_s', 'outcome_time'):
            lag = time[None, :] + onset[:, None] - trials[event].to_numpy()[:, None]
            values = temporal_basis(lag, -.5, 3., count)
            gated = (values[:, :, None, :] * np.eye(4)[condition][:, None, :, None]).reshape(T, 35, -1)
            pieces.append(gated)
            if event in ('onset_s', 'offset_s'):
                event_pieces.append(gated)
        recording_time = onset / 60
        slow = temporal_basis(recording_time, 0., max(recording_time.max(), 1.), cfg.time_basis_count)[:, 1:]
        # Interactions permit tuning-shape drift, not just an intercept drift.
        kernel = np.concatenate(event_pieces, axis=-1)
        pieces.append((kernel[..., None] * slow[:, None, None, :]).reshape(T, 35, -1))
        pieces.append(np.broadcast_to(slow[:, None], (T, 35, slow.shape[-1])))
        duration = trials.bout_duration_s.to_numpy()
        moving = (time[None] >= 0) & (time[None] <= duration[:, None])
        pieces.append((moving[:, :, None] * np.eye(4)[condition][:, None, :]))
        for name in ('running', 'lick_left', 'lick_right'):
            signal = np.log1p(signals[name])
            pieces.append(signal[..., None])
            pieces.append(signal[..., None] * basis[None])
        context = trials[['previous_left', 'previous_right', 'previous_reward',
                          'reward_probabilityL', 'reward_probabilityR']].fillna(0).to_numpy()
        pieces.append((context[:, None, :, None] * basis[None, :, None]).reshape(T, 35, -1))
    else:
        pieces = [np.broadcast_to(basis[None], (T, 35, count))]
        fine_time = np.arange(175) * .02 - .49
        lag_basis = temporal_basis(time[:, None] - fine_time[None, :], -.5, 3., count)
        for channel in range(2):
            pieces.append(np.einsum('tf,bfk->tbk', data['events'][:, channel], lag_basis))
    result = np.concatenate(pieces, axis=-1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite behavioral design')
    return result, basis


def masked_population(counts, baseline, scale, hidden):
    fine_hidden = np.repeat(hidden, 5, axis=-1)
    visible = np.where(fine_hidden, 0., counts)
    values = np.arcsinh((visible / .02 - baseline[..., None]) / scale[None, :, None])
    values[fine_hidden] = 0
    return np.concatenate([values.reshape(len(counts), -1), hidden.reshape(len(counts), -1)], axis=1).astype(np.float32)


def population_scores(data, train, evaluate, cfg):
    matrices = [masked_population(data['counts'][train], data['baseline'][train], data['scale'], mask[train])
                for mask in data['masks']]
    fitting = np.concatenate(matrices)
    scoring = masked_population(data['counts'][evaluate], data['baseline'][evaluate], data['scale'], data['hidden'][evaluate])
    # Verify hidden target counts cannot influence any neural predictor.
    poisoned = data['counts'][evaluate[:2]].copy()
    hidden = data['hidden'][evaluate[:2]]
    poisoned[np.repeat(hidden, 5, -1)] += 10000
    np.testing.assert_array_equal(scoring[:2], masked_population(poisoned, data['baseline'][evaluate[:2]],
                                                               data['scale'], hidden))
    pca = PCA(n_components=max(cfg.population_dimensions), svd_solver='randomized',
              whiten=True, random_state=cfg.seed)
    pca.fit(fitting)
    return pca.transform(fitting).astype(np.float32), pca.transform(scoring).astype(np.float32), pca


def population_design(base, basis, rows, scores, rank, repeats=1):
    common = np.tile(base[rows], (repeats, 1, 1))
    coupling = (scores[:, None, :rank, None] * basis[None, :, None, :]).reshape(len(scores), 35, -1)
    return np.concatenate([common, coupling], axis=-1)
