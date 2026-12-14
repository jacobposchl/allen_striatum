"""Describe neuron geometry and matching after subtracting rate-predicted means."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import pairwise_distances, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer


STAGES = ('Raw', 'Centered', 'Linear residual', 'Spline residual')
KEYS = ['recording_id', 'source_unit_row']


def fit_rate_effect(log_rate, values, stage):
    """Fit a common across-neuron conditional mean, without session covariates."""
    if stage == 'Raw':
        return None
    if stage == 'Centered':
        return values.mean(0)
    model = (LinearRegression() if stage == 'Linear residual' else
             make_pipeline(SplineTransformer(n_knots=6, degree=3, knots='quantile',
                                             include_bias=False, extrapolation='linear'),
                           LinearRegression()))
    return model.fit(log_rate[:, None], values)


def subtract_rate_effect(values, log_rate, fitted):
    if fitted is None:
        return values.copy()
    predicted = fitted if isinstance(fitted, np.ndarray) else fitted.predict(log_rate[:, None])
    return values - predicted


def neighbor_metrics(frame, values, bins):
    rows, per_unit = [], []
    for metric in ('cosine', 'euclidean'):
        distances = pairwise_distances(values, metric=metric)
        np.fill_diagonal(distances, np.inf)
        neighbors = np.argsort(distances, axis=1)[:, :15]
        for field, labels in [('session', frame.recording_id.to_numpy()),
                              ('animal', frame.animal.to_numpy()), ('rate_quintile', bins)]:
            same = (labels[neighbors] == labels[:, None]).mean(1)
            counts = pd.Series(labels).value_counts()
            chance = (pd.Series(labels).map(counts).to_numpy()-1)/(len(labels)-1)
            rows.append(dict(distance=metric, grouping=field, same_fraction=same.mean(),
                             chance_fraction=chance.mean()))
            if metric == 'cosine':
                per_unit.append(frame[KEYS].assign(grouping=field, same_fraction=same))
    return rows, pd.concat(per_unit, ignore_index=True)


def cross_validated_rate_readout(frame, values, log_rate):
    """Refit rate removal AND a nonlinear readout inside each session-grouped fold."""
    predictions = {stage: np.empty(len(frame)) for stage in STAGES}
    predictions['fold'] = np.empty(len(frame), dtype=int)
    for fold, (train, test) in enumerate(GroupKFold(5).split(values, groups=frame.recording_id)):
        predictions['fold'][test] = fold
        for stage in STAGES:
            effect = fit_rate_effect(log_rate[train], values[train], stage)
            train_values = subtract_rate_effect(values[train], log_rate[train], effect)
            test_values = subtract_rate_effect(values[test], log_rate[test], effect)
            readout = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5,
                                         max_features=1.0, random_state=0, n_jobs=4)
            readout.fit(train_values, log_rate[train])
            predictions[stage][test] = readout.predict(test_values)
    return predictions


def load_matched_analyses(folders):
    frames, embeddings, provenance = {}, {}, {}
    for name, folder in folders.items():
        metadata = pd.read_csv(folder/'unit_metadata.csv', dtype={'animal': str})
        frame = pd.read_csv(folder/'umap_coordinates_excluding_2025-04-08.csv', dtype={'animal': str})
        source, target = (pd.MultiIndex.from_frame(f[KEYS]) for f in (metadata, frame))
        rows = source.get_indexer(target)
        if not source.is_unique or not target.is_unique or (rows < 0).any():
            raise ValueError('Missing or duplicate neuron identities')
        with np.load(folder/'neuron_embeddings.npz') as saved:
            embeddings[name] = saved['trained'][rows].astype(np.float64)
        frames[name] = frame
        provenance[name] = json.loads((folder/'provenance.json').read_text())
    frame = next(iter(frames.values()))
    for other in frames.values():
        pd.testing.assert_frame_equal(frame[KEYS+['animal', 'sampled_firing_rate_hz']],
                                      other[KEYS+['animal', 'sampled_firing_rate_hz']])
    if frame.session.str.startswith('2025-04-08').any():
        raise ValueError('Expected April 8 exclusion to match the previous analysis')
    if any(v.shape != (len(frame), 128) or not np.isfinite(v).all() for v in embeddings.values()):
        raise ValueError('Expected finite 128D neuron embeddings')
    rates = frame.sampled_firing_rate_hz.to_numpy()
    if not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError('Positive, finite firing rates required')
    return frame, embeddings, provenance


def run(original, matched, output):
    from umap import UMAP
    from src.embeddings.rate_residual_retrieval import evaluate_windows
    from src.embeddings.rate_residual_plots import plot_maps, plot_summary

    folders = {'Original': Path(original), 'Rate-matched': Path(matched)}
    output = Path(output)
    frame, embeddings, provenance = load_matched_analyses(folders)
    output.mkdir(parents=True, exist_ok=False)
    log_rate = np.log10(frame.sampled_firing_rate_hz.to_numpy())
    bins = pd.qcut(log_rate, 5, labels=False)
    effects, geometries, coordinates = {}, [], []
    metrics, per_unit, readout_rows, readout_predictions = [], [], [], []
    for name, values in embeddings.items():
        print(f'{name}: computing rate residuals and session-grouped readout', flush=True)
        predictions = cross_validated_rate_readout(frame, values, log_rate)
        prediction_table = frame[KEYS].assign(model=name, observed_log10_hz=log_rate)
        for field, prediction in predictions.items():
            prediction_table[field] = prediction
        readout_predictions.append(prediction_table)
        effects[name] = {}
        total_variance = np.square(values-values.mean(0)).sum()
        model_maps = {}
        for stage in STAGES:
            effect = fit_rate_effect(log_rate, values, stage)
            effects[name][stage] = effect
            residual = subtract_rate_effect(values, log_rate, effect)
            if not np.isfinite(residual).all() or (np.linalg.norm(residual, axis=1) < 1e-10).any():
                raise ValueError('Invalid residuals for cosine distances')
            score_rows, unit_rows = neighbor_metrics(frame, residual, bins)
            metrics.extend(dict(model=name, stage=stage, **row) for row in score_rows)
            per_unit.append(unit_rows.assign(model=name, stage=stage))
            removed = 1-np.square(residual-residual.mean(0)).sum()/total_variance
            readout_rows.append(dict(model=name, stage=stage, centered_variance_removed=removed,
                                     nonlinear_rate_group_cv_r2=r2_score(log_rate, predictions[stage])))
            geometries.append((name, stage, residual))
            print(f'  {stage}: variance removed={removed:.1%}; nonlinear rate CV R2='
                  f'{readout_rows[-1]["nonlinear_rate_group_cv_r2"]:.3f}', flush=True)
            # The centering-only control is quantified in full dimensions; show the rate interventions.
            if stage == 'Centered':
                continue
            xy = (frame[['trained_umap_1', 'trained_umap_2']].to_numpy() if name == 'Original' and stage == 'Raw'
                  else UMAP(n_neighbors=15, min_dist=.1, metric='cosine', random_state=0,
                            n_jobs=1).fit_transform(residual))
            model_maps[stage] = xy
            coordinates.append(frame.assign(model=name, stage=stage, umap_1=xy[:, 0], umap_2=xy[:, 1]))
        plot_maps(frame, model_maps, name, output)
    metrics = pd.DataFrame(metrics)
    readout = pd.DataFrame(readout_rows)
    metrics.to_csv(output/'neighbor_metrics.csv', index=False)
    pd.concat(per_unit).to_csv(output/'unit_neighbor_metrics.csv', index=False)
    readout.to_csv(output/'rate_readout.csv', index=False)
    pd.concat(readout_predictions).to_csv(output/'cross_validated_rate_predictions.csv', index=False)
    pd.concat(coordinates).to_csv(output/'umap_coordinates.csv', index=False)
    # The cache supports follow-up diagnostics without refitting the same transforms.
    cache = output/'cache'
    cache.mkdir()
    np.savez_compressed(cache/'residual_embeddings.npz',
                        **{f'{name}_{stage}': values for name, stage, values in geometries})
    retrieval = evaluate_windows(frame, folders, provenance, effects, output)
    plot_summary(metrics, retrieval, output)
    (output/'methods.txt').write_text(
        'Training-cohort diagnostic; no model training or held-out-encoder generalization.\n'
        'Same 1012 CP/ACB neurons, excluding 2025-04-08; no rate-percentile filtering.\n'
        '128D pre-projector neuron embeddings; session means over active sampled 20 s windows.\n'
        'Rate: original spikes / total sampled-window duration, including silent windows.\n'
        'Raw, centering-only, OLS on log10 Hz, and cubic spline on log10 Hz (6 quantile knots).\n'
        'Each geometry transform fits all selected neurons together, without session/animal covariates.\n'
        'Subtract fitted conditional means; nonlinear rate information can remain in residual variance or shape.\n'
        'Neighbors: 15 nearest other neurons, cosine and Euclidean, full 128D. Chance accounts for group size.\n'
        'Nonlinear rate readout: ExtraTrees, 200 trees, min leaf 5, seed 0; 5 session-grouped folds.\n'
        'Both residualization and readout fit on each training fold; correction uses each test neuron rate.\n'
        'Do not compare this nonlinear readout directly with the previous ridge readout.\n'
        'UMAP: cosine, 15 neighbors, min_dist .1, seed 0, independent 2D fits; not an effect-size measure.\n'
        'Retrieval: same 12 window pairs/recording as previous evaluation; frozen encoders, dropout off.\n'
        'Matching uses 128D pre-projector window embeddings, unlike prior contrastive-projector scores.\n'
        'Both windows receive the same per-neuron rate-predicted subtraction fitted to neuron means.\n'
        'This rate-informed transformation is a descriptive diagnostic, not a rate-blind decoder or causal intervention.\n'
        'Similar-rate candidates use eligible-recording rate within .5 log2 Hz; >=2 distractors.\n'
        'Both directions, exact tie credit, equal neuron weight; pair windows do not overlap.\n'
        'Removing rate-correlated biological differences is possible; this does not identify causality.\n'
        + '\n'.join(f'{name}: {folder}' for name, folder in folders.items())+'\n')
    print(metrics.query("distance == 'cosine'").to_string(index=False), flush=True)
    print(retrieval.to_string(index=False), flush=True)
    print(f'Saved diagnostic: {output}', flush=True)
