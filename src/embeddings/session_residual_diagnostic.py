"""Subtract session offsets and quantify remaining identity and rate structure."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer

from src.embeddings.rate_matched_retrieval import retrieval_accuracy
from src.embeddings.rate_residual_diagnostic import KEYS, neighbor_metrics
from src.embeddings.rate_residual_plots import plot_maps


STAGES = ('Raw', 'Centered', 'Session residual', 'Session + rate')


def fit_effect(frame, values, stage):
    if stage == 'Raw':
        return None
    if stage == 'Centered':
        return values.mean(0)
    levels = np.unique(frame.recording_id)
    design = (frame.recording_id.to_numpy()[:, None] == levels).astype(float)
    spline = None
    if stage == 'Session + rate':
        spline = SplineTransformer(n_knots=6, degree=3, knots='quantile',
                                   include_bias=False, extrapolation='linear')
        rate_basis = spline.fit_transform(np.log10(frame.sampled_firing_rate_hz.to_numpy())[:, None])
        design = np.c_[design, rate_basis]
    elif stage != 'Session residual':
        raise ValueError(f'Unknown correction: {stage}')
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    return levels, spline, coefficients


def predicted_effect(frame, effect, dimensions):
    if effect is None:
        return np.zeros((len(frame), dimensions))
    if isinstance(effect, np.ndarray):
        return np.broadcast_to(effect, (len(frame), dimensions))
    levels, spline, coefficients = effect
    design = (frame.recording_id.to_numpy()[:, None] == levels).astype(float)
    if not (design.sum(1) == 1).all():
        raise ValueError('Cannot correct an unknown session without estimating its offset')
    if spline is not None:
        design = np.c_[design, spline.transform(np.log10(frame.sampled_firing_rate_hz.to_numpy())[:, None])]
    return design @ coefficients


def session_readout(frame, values):
    """Decode known sessions in held-out neurons; nuisance fits use training neurons only."""
    labels = frame.recording_id.to_numpy()
    predictions = {stage: np.empty(len(frame), dtype=object) for stage in STAGES}
    predictions['fold'] = np.empty(len(frame), dtype=int)
    for fold, (train, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(values, labels)):
        predictions['fold'][test] = fold
        for stage in STAGES:
            effect = fit_effect(frame.iloc[train], values[train], stage)
            x_train = values[train]-predicted_effect(frame.iloc[train], effect, values.shape[1])
            x_test = values[test]-predicted_effect(frame.iloc[test], effect, values.shape[1])
            classifier = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=5,
                                             max_features=1.0, class_weight='balanced',
                                             random_state=0, n_jobs=4)
            classifier.fit(x_train, labels[train])
            predictions[stage][test] = classifier.predict(x_test)
    return predictions


def matching_scores(frame, windows, offsets, model):
    tables = []
    for session, group in frame.groupby('recording_id', sort=False):
        rows = group.index.to_numpy()
        for stage, correction in offsets.items():
            values = windows[:, :, rows].astype(float)-correction[None, None, rows]
            norms = np.linalg.norm(values, axis=-1, keepdims=True)
            if not np.isfinite(values).all() or not (norms > 0).all():
                raise ValueError('Invalid corrected window embeddings')
            normalized = values/norms
            for metric in ['cosine', 'euclidean']:
                observed = []
                for pair in range(len(windows)):
                    similarity = (normalized[pair, 0] @ normalized[pair, 1].T if metric == 'cosine'
                                  else -cdist(values[pair, 0], values[pair, 1], metric='sqeuclidean'))
                    observed.append(retrieval_accuracy(similarity, np.ones_like(similarity, dtype=bool)))
                tables.append(group[KEYS].assign(model=model, stage=stage, distance=metric,
                                                accuracy=np.mean(observed, axis=0), chance=1/len(rows)))
    return pd.concat(tables, ignore_index=True)


def plot_summary(metrics, retrieval, readout, output):
    import matplotlib.pyplot as plt
    colors = ['#365C99', '#929DAA', '#D39C31', '#27877E']
    fig, axes = plt.subplots(2, 4, figsize=(19, 9))
    for row, model in enumerate(['Original', 'Rate-matched']):
        for column, grouping in enumerate(['session', 'rate_quintile']):
            table = metrics.query('model == @model and distance == "cosine" and grouping == @grouping').set_index('stage').loc[list(STAGES)]
            axes[row, column].bar(range(4), table.same_fraction*100, color=colors)
            axes[row, column].axhline(table.chance_fraction.iloc[0]*100, ls='--', color='#667788', label='Chance')
            axes[row, column].set(title=f'{model} · '+('Same-session neighbors' if column == 0 else 'Same-rate neighbors'), ylabel='Neighbors (%)')
        table = retrieval.query('model == @model and distance == "cosine"').set_index('stage').loc[list(STAGES)]
        axes[row, 2].bar(range(4), table.accuracy*100, color=colors)
        axes[row, 2].axhline(table.chance.iloc[0]*100, ls='--', color='#667788', label='Chance')
        axes[row, 2].set(title=f'{model} · Neuron matching', ylabel='Correct matches (%)')
        table = readout.query('model == @model').set_index('stage').loc[list(STAGES)]
        axes[row, 3].bar(range(4), table.balanced_accuracy*100, color=colors)
        axes[row, 3].axhline(10, ls='--', color='#667788', label='Chance')
        axes[row, 3].set(title=f'{model} · Session readout', ylabel='Balanced accuracy (%)')
        for ax in axes[row]:
            for patch in ax.patches:
                value = patch.get_height()
                ax.text(patch.get_x()+patch.get_width()/2, value+1, f'{value:.1f}', ha='center', fontsize=9)
            ax.set_ylim(0, max(patch.get_height() for patch in ax.patches)+12)
            ax.set_xticks(range(4), ['Raw', 'Centered', 'Session', 'Session\n+ rate'])
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Session residualization · offsets removed, remaining structure measured', fontsize=19, weight='bold')
    fig.text(.045, .025,
             '1,012 CP/ACB neurons · 10 sessions · frozen 10-epoch nuCLR · April 8 excluded. Session correction subtracts the per-session mean embedding.\n'
             'Session + rate jointly regresses each coordinate on session indicators and a cubic spline of log10 Hz (6 quantile knots). Geometry fits use all neurons.\n'
             'Neighbors: k=15, 128D cosine. Matching: 12 non-overlapping window pairs/session, 128D pre-projector cosine, equal neuron weight.\n'
             'Session readout: nonlinear ExtraTrees, 5 stratified neuron folds within known sessions; both correction and classifier fit on training neurons only.\n'
             'Correction uses known session labels (and observed rate in the joint model). Descriptive training-cohort diagnostic, not new-session generalization.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.045, right=.98, top=.9, bottom=.22, wspace=.3, hspace=.35)
    fig.savefig(output/'session_residual_diagnostic.png', dpi=170, facecolor='white')
    plt.close(fig)


def run(previous, output):
    from umap import UMAP
    previous, output = Path(previous), Path(output)
    saved_coordinates = pd.read_csv(previous/'umap_coordinates.csv', dtype={'animal': str})
    frame = saved_coordinates.query('model == "Original" and stage == "Raw"').reset_index(drop=True)
    if len(frame) != 1012 or not pd.MultiIndex.from_frame(frame[KEYS]).is_unique:
        raise ValueError('Expected the same 1012 unique neurons as the previous diagnostic')
    for model in ['Original', 'Rate-matched']:
        other = saved_coordinates.query('model == @model and stage == "Raw"').reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[KEYS], other[KEYS])
    output.mkdir(parents=True, exist_ok=False)
    bins = pd.qcut(frame.sampled_firing_rate_hz, 5, labels=False).to_numpy()
    metrics, unit_metrics, readouts, predictions, matching, maps = [], [], [], [], [], []
    residual_cache = {}
    with np.load(previous/'cache/residual_embeddings.npz') as saved, np.load(previous/'cache/window_embeddings.npz') as windows:
        for model in ['Original', 'Rate-matched']:
            raw = saved[f'{model}_Raw'].astype(float)
            if raw.shape != (len(frame), 128) or not np.isfinite(raw).all() or windows[model].shape != (12, 2, len(frame), 128):
                raise ValueError('Invalid cached embeddings')
            print(f'{model}: evaluating remaining nonlinear session information', flush=True)
            decoded = session_readout(frame, raw)
            prediction_table = frame[KEYS].assign(model=model)
            for field, values in decoded.items():
                prediction_table[field] = values
            predictions.append(prediction_table)
            offsets, model_maps = {}, {}
            total_variance = np.square(raw-raw.mean(0)).sum()
            for stage in STAGES:
                offsets[stage] = predicted_effect(frame, fit_effect(frame, raw, stage), raw.shape[1])
                residual = raw-offsets[stage]
                if stage.startswith('Session'):
                    for rows in frame.groupby('recording_id').indices.values():
                        np.testing.assert_allclose(residual[rows].mean(0), 0, atol=1e-10)
                removed = 1-np.square(residual-residual.mean(0)).sum()/total_variance
                score_rows, unit_rows = neighbor_metrics(frame, residual, bins)
                metrics.extend(dict(model=model, stage=stage, **row) for row in score_rows)
                unit_metrics.append(unit_rows.assign(model=model, stage=stage))
                accuracy = balanced_accuracy_score(frame.recording_id, decoded[stage])
                readouts.append(dict(model=model, stage=stage, balanced_accuracy=accuracy, chance=.1,
                                     centered_variance_removed=removed))
                residual_cache[f'{model}_{stage}'] = residual
                print(f'  {stage}: removed {removed:.1%} variance; session readout {accuracy:.1%}', flush=True)
                if stage == 'Centered':
                    continue
                xy = (saved_coordinates.query('model == @model and stage == "Raw"')[['umap_1','umap_2']].to_numpy()
                      if stage == 'Raw' else UMAP(n_neighbors=15, min_dist=.1, metric='cosine',
                                                  random_state=0, n_jobs=1).fit_transform(residual))
                model_maps[stage] = xy
                maps.append(frame.drop(columns=['model', 'stage', 'umap_1', 'umap_2']).assign(
                    model=model, stage=stage, umap_1=xy[:, 0], umap_2=xy[:, 1]))
            matching.append(matching_scores(frame, windows[model], offsets, model))
            plot_maps(frame, model_maps, model, output, session_effect=True)
    metrics, readouts = pd.DataFrame(metrics), pd.DataFrame(readouts)
    unit_retrieval = pd.concat(matching, ignore_index=True)
    retrieval = unit_retrieval.groupby(['model', 'stage', 'distance'], sort=False)[['accuracy','chance']].mean().reset_index()
    metrics.to_csv(output/'neighbor_metrics.csv', index=False)
    pd.concat(unit_metrics).to_csv(output/'unit_neighbor_metrics.csv', index=False)
    readouts.to_csv(output/'session_readout.csv', index=False)
    pd.concat(predictions).to_csv(output/'session_readout_predictions.csv', index=False)
    unit_retrieval.to_csv(output/'unit_retrieval.csv', index=False)
    retrieval.to_csv(output/'retrieval_summary.csv', index=False)
    pd.concat(maps).to_csv(output/'umap_coordinates.csv', index=False)
    (output/'cache').mkdir()
    np.savez_compressed(output/'cache/residual_embeddings.npz', **residual_cache)
    plot_summary(metrics, retrieval, readouts, output)
    (output/'methods.txt').write_text(
        f'Source cached diagnostic: {previous.resolve()}\n'
        'No model retraining or new data. Same 1012 CP/ACB neurons, 10 sessions, 4 animals; April 8 excluded.\n'
        'Session means are across neurons within each recording, using session-averaged 128D pre-projector embeddings.\n'
        'Corrections: raw, global centering, session indicators, session indicators + cubic log10-rate spline.\n'
        'Joint OLS fit is simultaneous, not sequential; 6 quantile knots, cubic, linear extrapolation.\n'
        'Geometry fits use all neurons. Session and animal means are zero after session correction by construction.\n'
        'This removes group offsets, not every nonlinear distributional difference, and may remove biological differences.\n'
        'Nearest neighbors: k=15 in 128D; cosine and Euclidean, group-size-adjusted random-neighbor reference.\n'
        'UMAP: independent cosine 2D fits, 15 neighbors, min_dist .1, seed 0; raw maps reused.\n'
        'Session decoder: ExtraTrees 200 trees, min leaf 5, all features, balanced class weights, seed 0.\n'
        '5 stratified folds of neurons within known sessions; nuisance fits and classifier use only training neurons.\n'
        'Correction of test neurons uses their known session label (and rate in joint correction); not an unknown-session classifier.\n'
        'Matching uses prior cached 12 non-overlapping 20 s window pairs/session, both directions, exact tie credit.\n'
        'Apply the same fitted offset to both windows. Within-recording candidate pool; equal neuron weighting.\n'
        'Cosine and Euclidean matching reported; session-only translation preserves Euclidean distances exactly.\n'
        'All analyses are training-cohort diagnostics; no claim of generalization to a new animal/session.\n')
    print(metrics.query('distance == "cosine"').to_string(index=False), flush=True)
    print(retrieval.query('distance == "cosine"').to_string(index=False), flush=True)
    print(f'Saved session diagnostic: {output}', flush=True)
