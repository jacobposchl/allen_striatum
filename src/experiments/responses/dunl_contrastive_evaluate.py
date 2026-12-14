"""Functional-neighbor validation and neuron-level visualizations for the pilot."""
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.data.io import resolve


@torch.no_grad()
def neuron_profiles(model, sessions, units, cfg):
    """Build all representations from the same sampled training trials only."""
    rng = np.random.default_rng(cfg.seed+100)
    n_units = len(units)
    learned = np.zeros((n_units, 4, cfg.model.dimension), np.float32)
    direct = np.zeros((n_units, 4, 10, 22), np.float32)
    background = np.zeros((n_units, 110), np.float32)
    raw_training = np.zeros((n_units, 4, 110), np.float32)
    counts = np.zeros((n_units, 4), int)
    model.eval()
    for session in sessions:
        trials = session['trials']
        global_ids = session['units'].unit_index.to_numpy()
        background[global_ids] = session['background']
        for condition in range(4):
            indices = np.flatnonzero(trials.split.eq('train') & trials.condition_id.eq(condition))
            if not len(indices):
                raise ValueError('Cannot pool neuron embeddings: missing training condition')
            raw_training[global_ids, condition] = session['counts'][indices].mean(0)
            counts[global_ids, condition] = len(indices)
            selected = rng.choice(indices, min(len(indices), cfg.evaluation.embedding_trials_per_condition), replace=False)
            for trial in selected:
                # Random populations avoid assigning a neuron a persistent position or group.
                groups = np.array_split(rng.permutation(len(global_ids)),
                    int(np.ceil(len(global_ids)/cfg.training.neurons_per_pair)))
                for group in groups:
                    x = session['features_gpu'][trial, torch.as_tensor(group, device='cuda')][None]
                    mask = torch.ones(x.shape[:2], dtype=torch.bool, device='cuda')
                    embedding, _ = model(x, mask)
                    learned[global_ids[group], condition] += embedding[0].cpu().numpy()/len(selected)
                    direct[global_ids[group], condition] += x[0].reshape(len(group), 10, 22, 5).mean(-1).cpu().numpy()/len(selected)
    train_smooth = gaussian_filter1d(raw_training, 2, axis=-1)
    return dict(learned=learned, direct=direct, background=background,
        raw_training=raw_training, train_smooth=train_smooth, training_counts=counts)


def nearest_neurons(values, units, count, across_recordings=False):
    values = np.asarray(values).reshape(len(units), -1)
    # Equal feature scaling is fit across neurons using their training-derived profiles.
    values = StandardScaler().fit_transform(values)
    distance = cdist(values, values, 'sqeuclidean')/values.shape[1]
    np.fill_diagonal(distance, np.inf)
    if across_recordings:
        record = units.recording_file.to_numpy()
        distance[record[:, None] == record[None]] = np.inf
    return np.argsort(distance, axis=1)[:, :count]


def functional_prediction(sessions, units, profiles, cfg, split='test'):
    """Neighbor selection and templates use training trials; score the requested split."""
    if split not in ['validation', 'test']:
        raise ValueError('Functional prediction requires a held-out trial split')
    train = profiles['train_smooth']
    center = train.mean((1, 2))
    scale = np.maximum(train.std((1, 2)), .05)
    normalized = (train-center[:, None, None])/scale[:, None, None]
    rows, neighbors = [], {}
    representations = {'contrastive': profiles['learned'], 'DUNL': profiles['direct'],
        'background': np.log(np.maximum(profiles['background'], 1e-5))}
    for scope in ['all_recordings', 'other_recordings']:
        predicted = {}
        for name, values in representations.items():
            nearest = nearest_neurons(values, units, cfg.evaluation.profile_neighbors,
                across_recordings=scope == 'other_recordings')
            neighbors[scope+'_'+name] = nearest
            predicted[name] = np.maximum(center[:, None, None]+scale[:, None, None]*normalized[nearest].mean(1), 1e-5)
        predicted['own_training_PSTH'] = train
        predicted['fixed_background'] = np.repeat(profiles['background'][:, None], 4, axis=1)
        for session in sessions:
            ids = session['units'].unit_index.to_numpy()
            weight = np.maximum(session['counts'][session['trials'].split.eq('train')].mean((0, 2)), .05)
            test = np.flatnonzero(session['trials'].split.eq(split))
            for local, unit in enumerate(ids):
                y = session['counts'][test, local].astype(float)
                conditions = session['trials'].condition_id.to_numpy()[test]
                for method, estimates in predicted.items():
                    error = np.mean((y-estimates[unit, conditions])**2)/weight[local]
                    rows.append(dict(unit_index=int(unit), recording_file=session['recording_file'],
                        animal=units.iloc[unit].animal, scope=scope, method=method, mse=error))
    return pd.DataFrame(rows), neighbors


def aggregate(scores, group_columns):
    return scores.groupby(group_columns, as_index=False).mse.mean()


def discovery_evaluation(model, sessions, units, cfg, history, audit, identity):
    output = resolve(cfg.output)
    profiles = neuron_profiles(model, sessions, units, cfg)
    functional, neighbors = functional_prediction(sessions, units, profiles, cfg)
    functional.to_csv(output/'functional_neighbor_scores.csv', index=False)
    aggregate(functional, ['scope', 'method']).to_csv(output/'functional_neighbor_summary.csv', index=False)
    aggregate(functional, ['scope', 'method', 'animal']).to_csv(output/'functional_neighbor_by_animal.csv', index=False)
    aggregate(audit, ['split', 'method', 'animal']).to_csv(output/'matching_by_animal.csv', index=False)
    np.savez_compressed(output/'neuron_profiles.npz', **profiles, **neighbors,
        unit_index=units.unit_index.to_numpy())
    # UMAP illustrates the pooled representations; no clusters are imposed.
    import umap
    coordinates = units.copy()
    for name in ['learned', 'direct']:
        values = StandardScaler().fit_transform(profiles[name].reshape(len(units), -1))
        reduced = PCA(n_components=min(32, values.shape[1]), random_state=cfg.seed).fit_transform(values)
        embedding = umap.UMAP(n_neighbors=30, min_dist=.3, random_state=cfg.seed, n_jobs=1).fit_transform(reduced)
        coordinates[name+'_x'], coordinates[name+'_y'] = embedding.T
    coordinates.to_csv(output/'neuron_embedding.csv', index=False)
    for unit_type in ['SUA', 'MUA']:
        if 'decoder_label' in units:
            ids = units.loc[units.decoder_label.str.lower().eq(unit_type.lower()), 'unit_index']
            subset = functional[functional.unit_index.isin(ids)]
            aggregate(subset, ['scope', 'method']).assign(unit_type=unit_type).to_csv(output/f'functional_neighbor_{unit_type.lower()}.csv', index=False)
    from src.experiments.responses.dunl_contrastive_plot import plot_results
    plot_results(history, audit, functional, identity, coordinates, profiles, cfg)
    print('Functional-neighbor test normalized MSE: '+str(functional.groupby(['scope', 'method']).mse.mean().round(5).to_dict()), flush=True)
