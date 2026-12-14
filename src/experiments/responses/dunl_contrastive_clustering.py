"""kNN graph communities in pre-projection neuron profiles, with held-out responses."""
import hashlib

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import adjusted_rand_score, pairwise_distances, silhouette_samples
from sklearn.preprocessing import StandardScaler

from src.data.io import resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.clustering.clustering import communities


def heldout_profiles(units, parent, cfg):
    cache = resolve(parent.resolved.feature_cache)
    profiles = np.empty((len(units), 4, 110), np.float32)
    trial_counts = np.empty((len(units), 4), int)
    for recording, group in units.groupby('recording_file'):
        group = group.sort_values('unit_index')
        trials = pd.read_csv(cache/(recording+'.csv'))
        with np.load(cache/(recording+'.npz')) as saved:
            if str(saved['fingerprint']) != parent.resolved.feature_fingerprint:
                raise ValueError('Frozen features have a different fingerprint')
            np.testing.assert_array_equal(saved['unit_index'], group.unit_index)
            counts = saved['counts']
        for condition in range(4):
            selected = np.flatnonzero(trials.split.eq('test') & trials.condition_id.eq(condition))
            if not len(selected):
                raise ValueError('Missing held-out trials for a plotted condition')
            profiles[group.unit_index, condition] = counts[selected].mean(0)
            trial_counts[group.unit_index, condition] = len(selected)
    return gaussian_filter1d(profiles, cfg.profile_smoothing_bins, axis=-1), trial_counts


def cluster_summary(units, labels, silhouette, test_profiles, training_profiles, representation):
    rows = []
    center = training_profiles.mean((1, 2))
    scale = np.maximum(training_profiles.std((1, 2)), .05)
    normalized = (test_profiles-center[:, None, None])/scale[:, None, None]
    for cluster in np.unique(labels):
        take = labels == cluster
        group = units[take]
        mean = normalized[take].mean(0).mean(0)
        rate = test_profiles[take].mean((1, 2))/.05
        rows.append(dict(representation=representation, cluster=int(cluster)+1,
            units=int(take.sum()), silhouette=float(silhouette[take].mean()),
            animals=int(group.animal.nunique()), recordings=int(group.recording_file.nunique()),
            max_animal_fraction=float(group.animal.value_counts(normalize=True).max()),
            cp=int(group.brain_region.eq('CP').sum()), acb=int(group.brain_region.eq('ACB').sum()),
            d1=int(group.label.eq('D1').sum()), d2=int(group.label.eq('D2').sum()),
            sua=int(group.decoder_label.eq('sua').sum()), median_test_rate_hz=float(np.median(rate)),
            peak_time_s=float(np.argmax(mean)*.05-.475), trough_time_s=float(np.argmin(mean)*.05-.475)))
    return rows, normalized


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    parent = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(cfg.unit_filters) != OmegaConf.to_container(parent.unit_filters):
        raise ValueError('Source and current unit filters differ')
    units = pd.read_csv(source/'units.csv')
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('Source cohort fails current unit filters')
    if not np.array_equal(units.unit_index, np.arange(len(units))):
        raise ValueError('Neuron profiles require the original contiguous unit order')
    coordinates = pd.read_csv(source/'neuron_embedding.csv')
    np.testing.assert_array_equal(coordinates.global_unit_id, units.global_unit_id)
    with np.load(source/'neuron_profiles.npz') as saved:
        np.testing.assert_array_equal(saved['unit_index'], units.unit_index)
        profiles = {key: saved[key] for key in ['learned', 'direct', 'background', 'train_smooth']}
    cfg.resolved = dict(method='Weighted union kNN graph with Louvain community detection',
        metric='Euclidean distance on standardized original feature dimensions; no UMAP coordinates used for clustering',
        learned_features='256 dimensions: 64-dimensional encoder embeddings before the projection head, pooled within four choice/outcome conditions',
        feature_trial_split='Training trials only; frozen DUNL had previously used train+validation',
        displayed_responses='Original held-out test spikes; per-unit normalization fitted on training response profiles',
        primary_chosen_before_results=True, source_fingerprint=parent.resolved.feature_fingerprint,
        checkpoint_sha256=hashlib.sha256((source/'model.pt').read_bytes()).hexdigest(),
        units=len(units), scope='Exploratory graph partitions; no claim of a uniquely correct cluster count')
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output/'config.yaml')
    test_profiles, test_counts = heldout_profiles(units, parent, cfg)
    test_count_table = pd.DataFrame(test_counts, columns=['omission_left', 'omission_right', 'reward_left', 'reward_right'])
    test_count_table.insert(0, 'unit_index', units.unit_index)
    test_count_table.to_csv(output/'heldout_condition_counts.csv', index=False)
    labels_by_representation, summaries, sensitivity, group_rows, stability = {}, [], [], [], []
    assignments = units.copy()
    for representation, key in [('contrastive', 'learned'), ('DUNL', 'direct'), ('background', 'background')]:
        values = profiles[key]
        if key == 'background':
            values = np.log(np.maximum(values, 1e-5))
        values = StandardScaler().fit_transform(values.reshape(len(units), -1))
        if not np.isfinite(values).all():
            raise ValueError('Non-finite neuron features')
        distance = pairwise_distances(values, metric='euclidean')
        np.fill_diagonal(distance, 0)
        labels, modularity = communities(distance, cfg.neighbors, cfg.seeds[0], cfg.resolution)
        assert len(labels) == len(units) and (labels >= 0).all()
        labels_by_representation[representation] = labels
        silhouette = silhouette_samples(distance, labels, metric='precomputed')
        assignments[representation+'_cluster'] = labels+1
        assignments[representation+'_silhouette'] = silhouette
        alternatives = []
        for neighbors in cfg.neighbor_sensitivity:
            for resolution in cfg.resolution_sensitivity:
                for seed in cfg.seeds:
                    if neighbors == cfg.neighbors and resolution == cfg.resolution and seed == cfg.seeds[0]:
                        alternative = labels
                    else:
                        alternative, _ = communities(distance, neighbors, seed, resolution)
                    ari = float(adjusted_rand_score(labels, alternative))
                    sensitivity.append(dict(representation=representation, neighbors=neighbors, resolution=resolution,
                        seed=seed, clusters=len(np.unique(alternative)), adjusted_rand_to_primary=ari))
                    if resolution == cfg.resolution and (neighbors != cfg.neighbors or seed != cfg.seeds[0]):
                        alternatives.append(alternative)
        for cluster in np.unique(labels):
            member = labels == cluster
            overlap = [max(np.sum(member & (other == label))/np.sum(member | (other == label))
                for label in np.unique(other)) for other in alternatives]
            stability.append(dict(representation=representation, cluster=int(cluster)+1,
                median_neighbor_seed_jaccard=float(np.median(overlap)), minimum_neighbor_seed_jaccard=float(np.min(overlap))))
        rows, normalized = cluster_summary(units, labels, silhouette, test_profiles, profiles['train_smooth'], representation)
        group_rows.extend(rows)
        summaries.append(dict(representation=representation, clusters=len(np.unique(labels)),
            silhouette=float(silhouette.mean()), modularity=modularity,
            median_neighbor_seed_ari=float(np.median([adjusted_rand_score(labels, other) for other in alternatives]))))
        print(representation+': '+str(summaries[-1]), flush=True)
    assignments.to_csv(output/'unit_clusters.csv', index=False)
    pd.DataFrame(summaries).to_csv(output/'clustering_summary.csv', index=False)
    pd.DataFrame(sensitivity).to_csv(output/'parameter_sensitivity.csv', index=False)
    pd.DataFrame(group_rows).to_csv(output/'cluster_profiles.csv', index=False)
    pd.DataFrame(stability).to_csv(output/'cluster_stability.csv', index=False)
    agreement = []
    names = list(labels_by_representation)
    for i, name in enumerate(names):
        for other in names[i+1:]:
            agreement.append(dict(first=name, second=other,
                adjusted_rand=float(adjusted_rand_score(labels_by_representation[name], labels_by_representation[other]))))
    pd.DataFrame(agreement).to_csv(output/'representation_agreement.csv', index=False)
    from src.experiments.responses.dunl_contrastive_clustering_plot import plot_results
    plot_results(coordinates, assignments, normalized, cfg)
    print(f'Finished clustering and held-out response plots: {output}', flush=True)
