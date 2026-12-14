"""Combined electrophysiology features, PCA, and exploratory mixture stability."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data.intervals import intersect
from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.tuning.cell_type_firing_distributions import spike_interval_metrics
from src.experiments.tuning.cell_type_waveform_distributions import harmonize_waveform_features
from src.experiments.tuning.waveform_spiking_pca_plot import draw_overview, draw_diagnostics


def spiking_metrics(spikes, windows, exposure):
    counts = np.diff(np.searchsorted(spikes, windows, side='left'), axis=1).ravel()
    if len(counts) < 2 or counts.mean() <= 0:
        return dict(precue_rate_hz=np.nan, precue_fano=np.nan, isi_cv2=np.nan, short_isi_fraction=np.nan)
    intervals_ms, local = spike_interval_metrics(spikes, exposure)
    return dict(precue_rate_hz=float(counts.sum()/np.diff(windows, axis=1).sum()),
                precue_fano=float(counts.var(ddof=1)/counts.mean()),
                isi_cv2=local['isi_cv2'],
                short_isi_fraction=float(np.mean(intervals_ms < 10)) if len(intervals_ms) else np.nan)


def collect_features(cfg):
    waveform_cfg = OmegaConf.load(resolve(cfg.waveform_config))
    cfg['waveform_feature_sources'] = waveform_cfg.feature_sources
    rows, half_rows, support = [], [[], []], []
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, units = selected_units(recording, unit_filters=cfg.unit_filters)
            units = units.loc[units.label.isin(cfg.labels)].copy()
            if units.empty:
                continue
            waveform = harmonize_waveform_features(units, cfg.waveform_feature_sources)
            exposure = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
            cues = recording.trials.goCue_start_time.to_numpy(float)
            windows = cues[:, None] + np.asarray(cfg.window_s)
            covered = np.zeros(len(cues), bool)
            for low, high in exposure:
                covered |= (windows[:, 0] >= low) & (cues < high)
            covered &= np.isfinite(cues)
            cues, windows = cues[covered], windows[covered]
            origin = float(recording.info['origin_s'])
            block = float(cfg.split_block_s)
            half_intervals = [[], []]
            for low, high in exposure:
                edges = np.r_[low, origin + np.arange(np.floor((low-origin)/block)+1,
                                                      np.ceil((high-origin)/block))*block, high]
                for start, stop in zip(edges[:-1], edges[1:]):
                    half_intervals[int(np.floor(((start+stop)/2-origin)/block)) % 2].append([start, stop])
            half_exposure = [np.asarray(x).reshape(-1, 2) for x in half_intervals]
            half_windows = []
            for intervals in half_exposure:
                keep = np.zeros(len(windows), bool)
                for low, high in intervals:
                    keep |= (windows[:, 0] >= low) & (windows[:, 1] <= high)
                half_windows.append(windows[keep])
            for index, unit in units.iterrows():
                spikes = recording.spikes(int(unit.source_unit_row))
                if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
                    raise ValueError('Invalid source spike timestamps')
                meta = dict(global_unit_id=unit.global_unit_id, animal=str(unit.animal),
                            session=unit.session, recording=path.stem, region=unit.ccf_acronym,
                            label=unit.label, sorting=unit.decoder_label, n_trials=len(windows))
                row = dict(**meta, **waveform.loc[index].to_dict(),
                           **spiking_metrics(spikes, windows, exposure))
                rows.append(row)
                for half in range(2):
                    half_rows[half].append(dict(**meta, **waveform.loc[index].to_dict(),
                                                **spiking_metrics(spikes, half_windows[half], half_exposure[half])))
            support.append(dict(recording=path.stem, source_identity=recording.identity,
                                units=len(units), trials=len(windows),
                                half0_trials=len(half_windows[0]), half1_trials=len(half_windows[1])))
            print(f'{path.stem}: {len(units)} units', flush=True)
    frame = pd.DataFrame(rows)
    if frame.empty or frame.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty unique units')
    reference_cfg = OmegaConf.load(resolve(cfg.cohort)/'config.yaml')
    if OmegaConf.to_container(reference_cfg.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Reference cohort has different eligibility')
    reference = pd.read_csv(resolve(cfg.cohort)/'unit_rates.csv').set_index('global_unit_id')
    if set(reference.index) != set(frame.global_unit_id):
        raise ValueError('Feature extraction changed the specified unit cohort')
    aligned = reference.loc[frame.global_unit_id]
    np.testing.assert_allclose(frame.precue_rate_hz, aligned.mean_rate_hz)
    np.testing.assert_array_equal(frame.n_trials, aligned.n_trials)
    return frame, [pd.DataFrame(x) for x in half_rows], pd.DataFrame(support)


def transform_features(frame, features):
    columns = []
    for name, spec in features.items():
        values = frame[name].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite {name}; no units silently excluded or imputed')
        if spec.transform == 'log10':
            if np.any(values <= 0):
                raise ValueError(f'{name} must be positive for log scaling')
            values = np.log10(values)
        elif spec.transform == 'log1p':
            if np.any(values < 0):
                raise ValueError(f'{name} must be nonnegative')
            values = np.log1p(values)
        elif spec.transform == 'arcsin_sqrt':
            if np.any((values < 0) | (values > 1)):
                raise ValueError(f'{name} must be a fraction')
            values = np.arcsin(np.sqrt(values))
        elif spec.transform != 'identity':
            raise ValueError(f'Unknown feature transformation: {spec.transform}')
        columns.append(values)
    return np.column_stack(columns)


def fit_axes(values, features, dimensions):
    scaler = StandardScaler().fit(values)
    if np.any(scaler.var_ <= 1e-12):
        raise ValueError('A feature has no useful variation')
    blocks = [spec.block for spec in features.values()]
    block_weights = np.array([1/np.sqrt(blocks.count(block)) for block in blocks])
    standardized = scaler.transform(values)
    pca = PCA(n_components=dimensions, svd_solver='full').fit(standardized*block_weights)
    return scaler, block_weights, pca, pca.transform(standardized*block_weights)


def mixture(scores, k, cfg, seed=None, initializations=None):
    model = GaussianMixture(n_components=int(k), covariance_type='full',
                            reg_covar=float(cfg.gmm_regularization), max_iter=500,
                            n_init=int(initializations or cfg.gmm_initializations),
                            random_state=int(cfg.seed if seed is None else seed)).fit(scores)
    if not model.converged_:
        raise ValueError(f'Mixture failed to converge for k={k}')
    return model


def run(cfg):
    require_compute()
    cfg = OmegaConf.merge(cfg, dict(unit_filters=load_unit_filters(cfg.get('unit_filters'))))
    if not 0 < cfg.pca_variance < 1 or cfg.split_block_s <= 0:
        raise ValueError('Invalid PCA variance or split-block duration')
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    frame, halves, support = collect_features(cfg)
    values = transform_features(frame, cfg.features)
    with threadpool_limits(limits=1):
        scaler, block_weights, pca, scores = fit_axes(values, cfg.features, float(cfg.pca_variance))
        candidates, models = [], {}
        for k in cfg.cluster_counts:
            model = mixture(scores, k, cfg)
            labels = model.predict(scores)
            models[k] = model
            candidates.append(dict(components=k, bic=model.bic(scores), aic=model.aic(scores),
                                   minimum_group_size=int(np.bincount(labels, minlength=k).min()),
                                   silhouette=silhouette_score(scores, labels) if 1 < len(np.unique(labels)) < len(labels) else np.nan))
        candidates = pd.DataFrame(candidates)
        best_k = int(candidates.loc[candidates.bic.idxmin(), 'components'])
        best = models[best_k]
        labels = best.predict(scores)
        order = np.argsort(best.means_[:, 0])
        remap = np.argsort(order) + 1
        frame['cluster'] = remap[labels]
        frame['membership_probability'] = best.predict_proba(scores).max(axis=1)
        for j in range(scores.shape[1]):
            frame[f'PC{j+1}'] = scores[:, j]
        rng = np.random.default_rng(cfg.seed)
        stability = []
        # Refit preprocessing and select component count independently in each subsample.
        if best_k > 1:
            for repeat in range(cfg.stability_repeats):
                keep = np.sort(rng.choice(len(frame), int(len(frame)*cfg.stability_fraction), replace=False))
                _, _, _, sub_scores = fit_axes(values[keep], cfg.features, scores.shape[1])
                submodels = {k: mixture(sub_scores, k, cfg, seed=int(rng.integers(2**31)), initializations=5)
                             for k in cfg.cluster_counts}
                selected_k = min(submodels, key=lambda k: submodels[k].bic(sub_scores))
                sub = submodels[best_k]
                stability.append(dict(repeat=repeat, units=len(keep),
                                      adjusted_rand=adjusted_rand_score(labels[keep], sub.predict(sub_scores)),
                                      selected_components=selected_k,
                                      selected_adjusted_rand=adjusted_rand_score(labels[keep], submodels[selected_k].predict(sub_scores))))
            print(f'Completed {len(stability)} unit-subsampling stability fits', flush=True)
        reliability, half_scores, half_labels = [], [], []
        for half in halves:
            transformed = transform_features(half, cfg.features)
            coordinates = pca.transform(scaler.transform(transformed)*block_weights)
            half_scores.append(coordinates)
            half_labels.append(mixture(coordinates, best_k, cfg).predict(coordinates))
        for name, spec in cfg.features.items():
            if spec.block == 'spiking':
                reliability.append(dict(feature=name, spearman_rho=spearmanr(halves[0][name], halves[1][name]).statistic))
        for j in range(scores.shape[1]):
            reliability.append(dict(feature=f'PC{j+1}', spearman_rho=spearmanr(half_scores[0][:, j], half_scores[1][:, j]).statistic))
        half_ari = adjusted_rand_score(half_labels[0], half_labels[1]) if best_k > 1 else np.nan
        sensitivity = []
        variants = {
            'all_features_no_pca_reduction': list(cfg.features),
            'without_waveform_amplitude': [name for name in cfg.features if name != 'amplitude_uv'],
            'waveform_only': [name for name, spec in cfg.features.items() if spec.block == 'waveform'],
            'spiking_only': [name for name, spec in cfg.features.items() if spec.block == 'spiking'],
        }
        for variant, names in variants.items():
            specs = {name: cfg.features[name] for name in names}
            columns = [list(cfg.features).index(name) for name in names]
            _, _, _, coordinates = fit_axes(values[:, columns], specs,
                                             None if variant == 'all_features_no_pca_reduction' else float(cfg.pca_variance))
            alternatives = {k: mixture(coordinates, k, cfg) for k in cfg.cluster_counts}
            selected_k = min(alternatives, key=lambda k: alternatives[k].bic(coordinates))
            selected_model = alternatives[selected_k]
            sensitivity.append(dict(variant=variant, selected_components=selected_k,
                                    retained_pcs=coordinates.shape[1],
                                    bic_improvement_over_one=alternatives[1].bic(coordinates)-selected_model.bic(coordinates),
                                    adjusted_rand_to_primary=adjusted_rand_score(labels, selected_model.predict(coordinates))))
    stability = pd.DataFrame(stability, columns=['repeat', 'units', 'adjusted_rand', 'selected_components', 'selected_adjusted_rand'])
    associations = pd.DataFrame([dict(metadata=column,
                                     adjusted_mutual_information=adjusted_mutual_info_score(frame[column].astype(str), frame.cluster))
                                 for column in ['label', 'animal', 'session', 'region', 'sorting']])
    loadings = pd.DataFrame(pca.components_.T, index=list(cfg.features),
                            columns=[f'PC{i+1}' for i in range(scores.shape[1])])
    standardized = pd.DataFrame(scaler.transform(values), columns=list(cfg.features))
    frame.to_csv(output/'unit_features_scores.csv', index=False)
    support.to_csv(output/'session_support.csv', index=False)
    candidates.to_csv(output/'mixture_selection.csv', index=False)
    loadings.to_csv(output/'pca_loadings.csv', index_label='feature')
    pd.DataFrame(dict(feature=list(cfg.features), center=scaler.mean_, scale=scaler.scale_,
                      block_weight=block_weights)).to_csv(output/'feature_scaling.csv', index=False)
    pd.DataFrame(dict(component=np.arange(1, scores.shape[1]+1),
                      explained_variance_ratio=pca.explained_variance_ratio_)).to_csv(output/'pca_variance.csv', index=False)
    stability.to_csv(output/'cluster_subsampling_stability.csv', index=False)
    pd.DataFrame(sensitivity).to_csv(output/'feature_sensitivity.csv', index=False)
    pd.DataFrame(reliability).to_csv(output/'spiking_split_reliability.csv', index=False)
    associations.to_csv(output/'cluster_metadata_associations.csv', index=False)
    composition = frame.groupby(['cluster', 'label', 'animal', 'region', 'sorting']).size().rename('units').reset_index()
    composition.to_csv(output/'cluster_composition.csv', index=False)
    standardized.groupby(frame.cluster).mean().to_csv(output/'cluster_feature_profiles.csv')
    summary = dict(units=len(frame), retained_pcs=scores.shape[1],
                   retained_variance=float(pca.explained_variance_ratio_.sum()), selected_components=best_k,
                   median_membership=float(frame.membership_probability.median()),
                   subsample_ari_median=float(stability.adjusted_rand.median()),
                   subsample_ari_q10=float(stability.adjusted_rand.quantile(.1)),
                   fraction_subsamples_select_same_k=float(stability.selected_components.eq(best_k).mean()),
                   spiking_half_cluster_ari=half_ari)
    pd.DataFrame([summary]).to_csv(output/'summary.csv', index=False)
    cfg['analysis_notes'] = dict(
        feature_scaling='transform_then_unit_variance_then_divide_by_sqrt_features_per_block',
        cluster_space='all_retained_PC_scores_without_whitening',
        cluster_selection='minimum_full_covariance_GMM_BIC_including_one_component',
        split_stability=f'alternating_{cfg.split_block_s:g}s_behavior_blocks_spiking_only_waveforms_unchanged',
        labels_used_for_fitting=False)
    OmegaConf.save(cfg, output/'config.yaml')
    draw_overview(frame, loadings, pca.explained_variance_ratio_, cfg, output)
    draw_diagnostics(frame, standardized, candidates, pca.explained_variance_ratio_, stability, cfg, output)
    print(pd.Series(summary).to_string())
    print(candidates.to_string(index=False))
    print('Cluster labels:\n'+pd.crosstab(frame.cluster, frame.label).to_string())
    print('Cluster animals:\n'+pd.crosstab(frame.cluster, frame.animal).to_string())
    print('Feature reliability:\n'+pd.DataFrame(reliability).to_string(index=False))
    print('Feature sensitivity:\n'+pd.DataFrame(sensitivity).to_string(index=False))
