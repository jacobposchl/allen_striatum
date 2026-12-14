"""Descriptive cluster profiles and assignment sensitivity; labels are fixed upstream."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from src.data.features import spike_features
from src.data.intervals import intersect
from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.tuning.waveform_spiking_pca import transform_features, fit_axes, mixture
from src.experiments.tuning.waveform_spiking_cluster_profiles_plot import draw_features, draw_composition, draw_responses


def assignment_stability(frame, source_cfg, cfg):
    values = transform_features(frame, source_cfg.features)
    columns = [name for name in frame if name.startswith('PC') and name[2:].isdigit()]
    scores = frame[columns].to_numpy(float)
    model = mixture(scores, 2, source_cfg)
    order = np.argsort(model.means_[:, 0])
    remap = np.argsort(order)+1
    np.testing.assert_array_equal(remap[model.predict(scores)], frame.cluster)
    geometry = []
    for cluster, index in enumerate(order, 1):
        eig = np.linalg.eigvalsh(model.covariances_[index])
        geometry.append(dict(cluster=cluster, weight=model.weights_[index],
                             rms_spread=np.sqrt(eig.sum()), generalized_sd=np.exp(np.log(eig).mean()/2),
                             log_ellipsoid_volume=np.log(eig).sum()/2))
    geometry = pd.DataFrame(geometry)
    geometry['center_distance'] = np.linalg.norm(model.means_[0]-model.means_[1])
    comparisons = []
    for covariance in ['full', 'tied']:
        for k in source_cfg.cluster_counts:
            candidate = GaussianMixture(n_components=k, covariance_type=covariance, random_state=source_cfg.seed,
                                         n_init=source_cfg.gmm_initializations, reg_covar=source_cfg.gmm_regularization,
                                         max_iter=500).fit(scores)
            if not candidate.converged_:
                raise ValueError('Covariance comparison failed to converge')
            comparisons.append(dict(covariance=covariance, components=k, bic=candidate.bic(scores)))
    rng = np.random.default_rng(cfg.seed)
    reference = frame.cluster.to_numpy(int)-1
    seen = np.zeros((2, len(frame)), int)
    agreement = np.zeros_like(seen)
    for repeat in range(int(cfg.stability_repeats)):
        train = np.sort(rng.choice(len(frame), int(len(frame)*cfg.stability_fraction), replace=False))
        scaler, weights, pca, train_scores = fit_axes(values[train], source_cfg.features, len(columns))
        fit = mixture(train_scores, 2, source_cfg, seed=int(rng.integers(2**31)), initializations=5)
        all_scores = pca.transform(scaler.transform(values)*weights)
        prediction = fit.predict(all_scores)
        contingency = np.zeros((2, 2), int)
        np.add.at(contingency, (prediction[train], reference[train]), 1)
        row, col = linear_sum_assignment(-contingency)
        mapping = np.empty(2, int)
        mapping[row] = col
        match = mapping[prediction] == reference
        included = np.zeros(len(frame), bool)
        included[train] = True
        for group, mask in enumerate([included, ~included]):
            seen[group, mask] += 1
            agreement[group, mask] += match[mask]
    if (seen == 0).any():
        raise ValueError('Every unit must be sampled and omitted at least once')
    frame = frame.copy()
    for group, name in enumerate(['included', 'omitted']):
        frame[name+'_fits'] = seen[group]
        frame[name+'_assignment_agreement'] = agreement[group]/seen[group]
    return frame, geometry, pd.DataFrame(comparisons)


def collect_response_profiles(frame, source_cfg, cfg):
    source_support = pd.read_csv(resolve(cfg.source)/'session_support.csv').set_index('recording')
    edges = np.arange(round((cfg.cue_window_s[1]-cfg.cue_window_s[0])/cfg.cue_bin_s)+1)*cfg.cue_bin_s+cfg.cue_window_s[0]
    centers = (edges[:-1]+edges[1:])/2
    records, curves, support = [], [], []
    for recording_id, part in frame.groupby('recording', sort=False):
        with Recording(resolve(source_cfg.recording_root)/(recording_id+'.h5')) as recording:
            if recording.identity != source_support.loc[recording_id, 'source_identity']:
                raise ValueError('Source recording changed since clustering')
            _, units = selected_units(recording, unit_filters=source_cfg.unit_filters)
            units = units.set_index('global_unit_id').loc[part.global_unit_id]
            exposure = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
            cues = recording.trials.goCue_start_time.to_numpy(float)
            covered = np.zeros(len(cues), bool)
            for low, high in exposure:
                covered |= (cues+edges[0] >= low) & (cues+edges[-1] <= high)
            cues = cues[covered & np.isfinite(cues)]
            if not len(cues):
                raise ValueError('No fully observed cue-response windows')
            windows = cues[:, None] + np.asarray(cfg.baseline_window_s)
            for unit in units.itertuples():
                spikes = recording.spikes(int(unit.source_unit_row))
                counts = np.diff(np.searchsorted(spikes, cues[:, None]+edges, side='left'), axis=1)
                raw = counts.mean(axis=0)/cfg.cue_bin_s
                baseline = np.diff(np.searchsorted(spikes, windows, side='left'), axis=1).sum()/np.diff(windows, axis=1).sum()
                smooth = gaussian_filter1d(raw, cfg.cue_smoothing_s/cfg.cue_bin_s, mode='nearest')
                extra = spike_features(spikes, exposure)
                rec = dict(global_unit_id=unit.Index, response_trials=len(cues), response_baseline_hz=baseline,
                           behavior_rate_hz=extra['firing_rate_hz'],
                           fraction_isi_under_2ms=extra['frac_isi_lt_2ms'],
                           isi_violations_ratio=extra['isi_violations_ratio'],
                           drift_ptp=unit.drift_ptp, snr=getattr(unit, 'snr', np.nan))
                for name, low, high in [('early_cue', 0, .5), ('later_cue', .5, 2)]:
                    mask = (centers >= low) & (centers < high)
                    rec[name+'_delta_hz'] = raw[mask].mean()-baseline
                records.append(rec)
                curves.append(dict(global_unit_id=unit.Index, **{f'{t:.3f}':value for t,value in zip(centers,smooth)}))
            support.append(dict(recording=recording_id, response_trials=len(cues), units=len(units),
                                source_identity=recording.identity))
    metadata = pd.DataFrame(records)
    frame = frame.merge(metadata, on='global_unit_id', validate='one_to_one')
    curves = pd.DataFrame(curves).set_index('global_unit_id').loc[frame.global_unit_id]
    return frame, centers, curves.to_numpy(float), pd.DataFrame(support)


def run(cfg):
    require_compute()
    source = resolve(cfg.source)
    source_cfg = OmegaConf.load(source/'config.yaml')
    if OmegaConf.to_container(source_cfg.unit_filters) != OmegaConf.to_container(load_unit_filters()):
        raise ValueError('Source cluster analysis uses different eligibility')
    frame = pd.read_csv(source/'unit_features_scores.csv')
    if set(frame.cluster) != {1, 2} or frame.global_unit_id.duplicated().any():
        raise ValueError('Expected two groups of unique units')
    with threadpool_limits(limits=1):
        frame, geometry, comparisons = assignment_stability(frame, source_cfg, cfg)
    print('Finished per-unit assignment stability and covariance checks', flush=True)
    frame, times, curves, support = collect_response_profiles(frame, source_cfg, cfg)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output/'unit_profiles.csv', index=False)
    support.to_csv(output/'session_support.csv', index=False)
    geometry.to_csv(output/'component_geometry.csv', index=False)
    comparisons.to_csv(output/'covariance_comparison.csv', index=False)
    curve_table = pd.DataFrame(curves, columns=[f'{t:.3f}' for t in times])
    curve_table.insert(0, 'global_unit_id', frame.global_unit_id.to_numpy())
    curve_table.to_csv(output/'unit_cue_psth_hz.csv', index=False)
    metrics = list(source_cfg.features)+['omitted_assignment_agreement', 'membership_probability',
              'fraction_isi_under_2ms', 'isi_violations_ratio', 'drift_ptp', 'snr',
              'early_cue_delta_hz', 'later_cue_delta_hz']
    records = []
    for cluster, part in frame.groupby('cluster'):
        for name in metrics:
            x = pd.to_numeric(part[name], errors='coerce').dropna()
            records.append(dict(cluster=cluster, feature=name, units=len(x), median=x.median(),
                                q25=x.quantile(.25), q75=x.quantile(.75), mean=x.mean()))
    pd.DataFrame(records).to_csv(output/'cluster_feature_summary.csv', index=False)
    composition = []
    for category in ['animal', 'session', 'label', 'region', 'sorting']:
        for (value, cluster), part in frame.groupby([category, 'cluster']):
            composition.append(dict(category=category, value=value, cluster=cluster, units=len(part)))
    pd.DataFrame(composition).to_csv(output/'cluster_composition.csv', index=False)
    cfg['source_extraction'] = source_cfg
    cfg['unit_filters'] = source_cfg.unit_filters
    cfg['notes'] = dict(assignment_agreement=f'repeat_{cfg.stability_fraction:.0%}_unit_fits_align_on_included_units_evaluate_omitted_units_fixed_k2',
                        response='all_fully_covered_go_cues_equal_unit_weight_descriptive_not_independent_validation',
                        feature_contrasts='descriptive_because_features_defined_clusters_no_significance_tests',
                        response_shading='middle_50_percent_of_units',
                        raw_waveforms='not_pooled_in_ms_because_sampling_frequency_missing_in_many_recordings')
    OmegaConf.save(cfg, output/'config.yaml')
    draw_features(frame, output)
    draw_composition(frame, output)
    draw_responses(frame, times, curves, output)
    print('Geometry:\n'+geometry.to_string(index=False))
    print('Assignment stability:\n'+frame.groupby('cluster').omitted_assignment_agreement.describe().to_string())
    print('Feature medians:\n'+frame.groupby('cluster')[metrics].median(numeric_only=True).to_string())
    print('Units retaining assignments >=90% of omitted-unit fits:',frame.omitted_assignment_agreement.ge(.9).sum())
    print('Model membership >=90%:',frame.membership_probability.ge(.9).sum())
