"""Projection robustness, behavioral covariates, and one-dimensional persistence of trial states."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.spatial import procrustes
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.metrics import pairwise_distances

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording


def topology(values, angular=True):
    """H1 in normalized-chord distance for latents, Euclidean distance for a display."""
    from ripser import ripser
    values = np.asarray(values, float)
    if angular:
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError('Zero-norm state has no angular metric')
        values = values / norms
    distances = pairwise_distances(values)
    scale = np.median(distances[np.triu_indices(len(values), 1)])
    distances /= scale
    diagram = ripser(distances, distance_matrix=True, maxdim=1)['dgms'][1]
    life = diagram[:, 1] - diagram[:, 0]
    return diagram, float(life.max(initial=0))


def run(cfg):
    require_compute()
    import umap
    import ripser
    source, output = Path(cfg.source), Path(cfg.output)
    saved = OmegaConf.load(source / 'config.yaml')
    table = pd.read_csv(source / 'coordinates.csv')
    rates = pd.read_csv(cfg.rate_source)
    rates = rates.loc[rates.recording_id.eq(saved.recording_id)].set_index('stored_trial_index')
    rates = rates.loc[table.stored_trial_index]
    if not np.allclose(rates.goCue_start_time, table.goCue_start_time):
        raise ValueError('Rate and state trial rows differ')
    for name in ['pre_cue_rate_hz', 'post_cue_rate_hz', 'population_rate_hz']:
        table[name] = rates[name].to_numpy()
    table['response_latency_s'] = table.choice_time - table.goCue_start_time
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Recording differs from latent source')
        origin = float(recording.info['clock']['origin_s'])
        licks = np.sort(np.concatenate([recording.events(f'{side}_lick') for side in ['left', 'right']])) - origin
        for prefix, start, stop in [('pre', table.window_start_s, table.goCue_start_time),
                                    ('post', table.goCue_start_time, table.window_stop_s)]:
            table[f'{prefix}_licks'] = np.searchsorted(licks, stop, side='left') - np.searchsorted(licks, start, side='left')
    with np.load(source / 'trial_features.npz') as f:
        states = f['dynamic'].astype(float)
        untrained = f['untrained_dynamic'].astype(float)
    if states.shape != (len(table), 64) or not np.isfinite(states).all():
        raise ValueError('Expected aligned 64D pre/post states')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    table.to_csv(output / 'trial_metadata.csv', index=False)
    spaces = dict(combined=states, pre=states[:, :32], post=states[:, 32:], untrained=untrained)
    pcas = {name: PCA().fit(values) for name, values in spaces.items()}
    pca_coords = {name: pcas[name].transform(values) for name, values in spaces.items()}
    pca_rows, associations = [], []
    covariates = ['goCue_start_time', 'pre_cue_rate_hz', 'post_cue_rate_hz', 'population_rate_hz',
                  'response_latency_s', 'pre_licks', 'post_licks', 'choice', 'reward']
    for name, model in pcas.items():
        for component, value in enumerate(model.explained_variance_ratio_):
            pca_rows.append(dict(representation=name, component=component+1, explained_variance=value,
                                 cumulative_variance=model.explained_variance_ratio_[:component+1].sum()))
        for j in range(min(4, pca_coords[name].shape[1])):
            for covariate in covariates:
                correlation = (spearmanr(pca_coords[name][:, j], table[covariate]).statistic
                               if table[covariate].nunique() > 1 else np.nan)
                associations.append(dict(representation=name, component=j+1, covariate=covariate, spearman_rho=correlation))
    pd.DataFrame(pca_rows).to_csv(output / 'pca_variance.csv', index=False)
    pd.DataFrame(associations).to_csv(output / 'pca_covariate_correlations.csv', index=False)
    original = table[['umap_1', 'umap_2']].to_numpy()
    maps = dict(original=original)
    # UMAP uses the saved float32 input, matching the original run; PCA/topology use float64.
    input_states = states.astype(np.float32)
    specifications = [dict(name='original', neighbors=30, min_dist=.1, seed=0)]
    for variant in cfg.umap_variants:
        print(f'UMAP sensitivity: {variant.name}', flush=True)
        maps[variant.name] = umap.UMAP(n_neighbors=int(variant.neighbors), min_dist=float(variant.min_dist),
                                      metric='cosine', random_state=int(variant.seed), n_jobs=1).fit_transform(input_states)
        specifications.append(OmegaConf.to_container(variant))
    for name in ['pre', 'post']:
        print(f'UMAP representation: {name}', flush=True)
        maps[name] = umap.UMAP(n_neighbors=30, min_dist=.1, metric='cosine', random_state=int(cfg.seed),
                              n_jobs=1).fit_transform(spaces[name].astype(np.float32))
    np.savez_compressed(output / 'cache/projections.npz', **maps, **{f'pca_{k}': v for k, v in pca_coords.items()})
    original_neighbors = np.argsort(pairwise_distances(states, metric='cosine'), axis=1)[:, 1:cfg.neighbor_count+1]
    baseline_neighbors = np.argsort(pairwise_distances(original), axis=1)[:, 1:cfg.neighbor_count+1]
    map_rows = []
    diagrams, topology_rows = [], []
    for spec in specifications:
        name = spec['name']
        coords = maps[name]
        neighbors = np.argsort(pairwise_distances(coords), axis=1)[:, 1:cfg.neighbor_count+1]
        _, _, disparity = procrustes(original, coords)
        map_rows.append(dict(**spec, trustworthiness=trustworthiness(states, coords, n_neighbors=cfg.neighbor_count, metric='cosine'),
                             original_neighbor_recall=np.mean([len(set(a)&set(b))/cfg.neighbor_count for a,b in zip(original_neighbors,neighbors)]),
                             saved_umap_neighbor_overlap=np.mean([len(set(a)&set(b))/cfg.neighbor_count for a,b in zip(baseline_neighbors,neighbors)]),
                             aligned_disparity=disparity))
    pd.DataFrame(map_rows).to_csv(output / 'umap_sensitivity.csv', index=False)
    for name, values in {**spaces, **{f'umap_{key}': maps[key] for key in maps}}.items():
        diagram, maximum = topology(values, angular=not name.startswith('umap_'))
        topology_rows.append(dict(representation=name, longest_lifetime=maximum, loops=len(diagram)))
        for birth, death in diagram:
            diagrams.append(dict(representation=name, birth=birth, death=death, lifetime=death-birth))
    null_rows = []
    rng = np.random.default_rng(cfg.seed)
    for name in ['combined', 'pre', 'post']:
        model = pcas[name]
        scores = pca_coords[name]
        for kind in (['covariance_gaussian', 'independent_pc_shuffle'] if name == 'combined' else ['covariance_gaussian']):
            print(f'Topology reference: {name}/{kind}, {cfg.null_repeats} replicates', flush=True)
            for repeat in range(cfg.null_repeats):
                surrogate = (rng.normal(size=scores.shape) * np.sqrt(model.explained_variance_)
                             if kind == 'covariance_gaussian' else np.column_stack([rng.permutation(scores[:, j]) for j in range(scores.shape[1])]))
                _, maximum = topology(model.inverse_transform(surrogate))
                null_rows.append(dict(representation=name, reference=kind, replicate=repeat, longest_lifetime=maximum))
    nulls = pd.DataFrame(null_rows)
    comparisons = []
    summary = pd.DataFrame(topology_rows)
    for (name, kind), group in nulls.groupby(['representation', 'reference']):
        observed = float(summary.loc[summary.representation.eq(name), 'longest_lifetime'].iloc[0])
        comparisons.append(dict(representation=name, reference=kind, observed_longest_lifetime=observed,
                                reference_median=group.longest_lifetime.median(), reference_q025=group.longest_lifetime.quantile(.025),
                                reference_q975=group.longest_lifetime.quantile(.975),
                                upper_tail_fraction=(1+group.longest_lifetime.ge(observed).sum())/(len(group)+1)))
    pd.DataFrame(diagrams).to_csv(output / 'persistence_diagrams.csv', index=False)
    summary.to_csv(output / 'topology_summary.csv', index=False)
    nulls.to_csv(output / 'topology_references.csv', index=False)
    pd.DataFrame(comparisons).to_csv(output / 'topology_comparisons.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(feature_sha256=sha256(source / 'trial_features.npz'), coordinates_sha256=sha256(source / 'coordinates.csv'),
                    umap_version=umap.__version__, ripser_version=ripser.__version__,
                    topology_definition='Vietoris-Rips H1; Euclidean chord distances between L2-normalized states. UMAP coordinates use Euclidean distance. Each distance matrix divided by its own median off-diagonal distance.',
                    topology_references='Gaussian draws match original mean and covariance in expectation; shuffled PCA scores preserve marginal PC distributions but break joint dependence. Same number of samples; exploratory reference comparisons, not biological significance tests.',
                    interpretation='Current trial dots concatenate two states. Plot shape or loops alone do not establish a cyclic neural variable; PCA, UMAP, and topology use no behavioral labels.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.forecasting.cue_geometry_plots import plot_results
    plot_results(table, maps, specifications, pcas, pca_coords, summary, nulls, output)
    print(pd.DataFrame(comparisons).to_string(index=False), flush=True)
    from src.experiments.forecasting.cue_geometry_phase import run as analyze_phase
    analyze_phase(cfg)
    print(f'Saved geometry diagnostics: {output}', flush=True)
