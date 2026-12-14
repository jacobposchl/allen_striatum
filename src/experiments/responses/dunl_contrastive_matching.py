"""Trial matching with disjoint reference and target neuron populations."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src.experiments.responses.dunl_contrastive_data import BEHAVIOR_COLUMNS


def standardize(values, training):
    values = np.asarray(values, dtype=np.float64)
    fit = values[training]
    count = np.isfinite(fit).sum(0)
    mean = np.nansum(fit, axis=0)/np.maximum(count, 1)
    filled = np.where(np.isfinite(values), values, mean)
    scale = np.maximum(filled[training].std(0), .1)
    return np.clip((filled-mean)/scale, -8, 8).astype(np.float32)


def allowed_pairs(trials, cfg):
    split = trials.split.to_numpy()
    condition = trials.condition_id.to_numpy()
    row = trials.source_trial_row.to_numpy()
    cue = trials.go_cue_s.to_numpy()
    return ((split[:, None] == split[None]) & (condition[:, None] == condition[None])
        & (np.abs(row[:, None]-row[None]) >= cfg.minimum_trial_separation)
        & (np.abs(cue[:, None]-cue[None]) >= 5.5))


def nearest(distance, allowed, count):
    order = np.argsort(np.where(allowed, distance, np.inf), axis=1)[:, :count]
    order[~np.take_along_axis(allowed, order, 1)] = -1
    return order


def setup(sessions, cfg):
    rng = np.random.default_rng(cfg.seed)
    support = []
    for session in sessions:
        trials = session['trials']
        training = trials.split.eq('train').to_numpy()
        allowed = allowed_pairs(trials, cfg.matching)
        raw_behavior = trials[BEHAVIOR_COLUMNS].to_numpy(float)
        behavior = np.concatenate([standardize(raw_behavior, training),
            standardize((~np.isfinite(raw_behavior)).astype(float), training)], 1)
        behavior_distance = cdist(behavior, behavior, 'sqeuclidean')/behavior.shape[1]
        fitting_pairs = allowed & training[:, None] & training[None]
        behavior_distance /= max(np.median(behavior_distance[fitting_pairs]), 1e-6)
        contributions = session['contributions']
        unit_scale = np.maximum(np.sqrt(np.mean(contributions[training]**2, axis=(0, 2, 3))),
            cfg.matching.contribution_scale_floor)
        pooled = contributions.reshape(*contributions.shape[:3], -1,
            cfg.matching.time_pool_bins).mean(-1)/unit_scale[None, :, None, None]
        partitions = []
        n_units = len(session['units'])
        for partition in range(cfg.matching.partitions):
            if partition % 2 == 0:
                shuffled = rng.permutation(n_units)
                cut = max(2, min(n_units-2, round(n_units*cfg.matching.reference_fraction)))
                reference, target = shuffled[:cut], shuffled[cut:]
            else:
                reference, target = target, reference
            descriptor = np.concatenate([pooled[:, reference].mean(1).reshape(len(trials), -1),
                pooled[:, reference].std(1).reshape(len(trials), -1),
                session['log_gain'][:, reference].mean(1)[:, None],
                session['log_gain'][:, reference].std(1)[:, None]], 1)
            descriptor = standardize(descriptor, training)
            neural_distance = cdist(descriptor, descriptor, 'sqeuclidean')/descriptor.shape[1]
            neural_distance /= max(np.median(neural_distance[fitting_pairs]), 1e-6)
            hybrid = cfg.matching.behavior_weight*behavior_distance+cfg.matching.neural_weight*neural_distance
            neighbors = {method: nearest(distance, allowed, cfg.matching.neighbors)
                for method, distance in [('random', rng.random(allowed.shape)),
                    ('behavior', behavior_distance), ('neural', neural_distance), ('hybrid', hybrid)]}
            assert not np.intersect1d(reference, target).size
            partitions.append(dict(reference=reference, target=target, neighbors=neighbors))
        session['partitions'] = partitions
        session['train_indices'] = np.flatnonzero(training & allowed.any(1))
        for split in ['train', 'validation', 'test']:
            rows = trials.split.eq(split).to_numpy()
            support.append(dict(recording_file=session['recording_file'], split=split,
                eligible_trials=int(rows.sum()), matchable_trials=int((rows & allowed.any(1)).sum()),
                minimum_candidates=int(allowed[rows].sum(1).min())))
    return pd.DataFrame(support)


def matching_audit(sessions, cfg):
    """Predict target counts from matched trials selected using reference neurons only."""
    rows = []
    for session in sessions:
        train = session['trials'].split.eq('train').to_numpy()
        weight = np.maximum(session['counts'][train].mean((0, 2)), .05)
        for split in ['validation', 'test']:
            anchors = np.flatnonzero(session['trials'].split.eq(split))
            loss = {key: np.zeros(len(weight)) for key in ['background', 'random', 'behavior', 'neural', 'hybrid']}
            n = np.zeros(len(weight))
            for partition in session['partitions'][:cfg.evaluation.matching_partitions]:
                target = partition['target']
                for anchor in anchors:
                    if partition['neighbors']['hybrid'][anchor, 0] < 0:
                        continue
                    y = session['counts'][anchor, target].astype(float)
                    loss['background'][target] += np.mean((y-session['background'][target])**2, 1)/weight[target]
                    for method in ['random', 'behavior', 'neural', 'hybrid']:
                        partners = partition['neighbors'][method][anchor]
                        partners = partners[partners >= 0]
                        predicted = session['predicted_counts'][partners][:, target].mean(0)
                        loss[method][target] += np.mean((y-predicted)**2, 1)/weight[target]
                    n[target] += 1
            for unit in np.flatnonzero(n):
                info = session['units'].iloc[unit]
                for method, value in loss.items():
                    rows.append(dict(unit_index=info.unit_index, recording_file=session['recording_file'],
                        animal=info.animal, split=split, method=method, mse=value[unit]/n[unit],
                        comparisons=int(n[unit])))
    return pd.DataFrame(rows)


def evaluation_pairs(sessions, cfg, split):
    rng = np.random.default_rng(cfg.seed+{'validation': 10, 'test': 20}[split])
    pairs = []
    for index, session in enumerate(sessions):
        available = np.flatnonzero(session['trials'].split.eq(split))
        available = available[session['partitions'][0]['neighbors']['hybrid'][available, 0] >= 0]
        chosen = rng.choice(available, min(len(available), cfg.evaluation.pairs_per_recording), replace=False)
        for i, anchor in enumerate(chosen):
            partition = session['partitions'][i % cfg.evaluation.matching_partitions]
            partners = partition['neighbors']['hybrid'][anchor]
            partner = rng.choice(partners[partners >= 0])
            neurons = rng.choice(partition['target'], min(len(partition['target']), cfg.training.neurons_per_pair), replace=False)
            pairs.append((index, anchor, partner, neurons))
    return pairs
