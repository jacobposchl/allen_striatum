"""Matched neuron-level biological readouts for the anchor-weighting pilot."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.checkpoints import load_model, checkpoint_identity
from src.data.dataset import RecordingView, selection_options
from src.training.sampling import PairIndex, sample_pair


@torch.no_grad()
def extract_neuron_features(checkpoint, reference, output, device='cuda'):
    """Replay exact diagnostic populations and average normalized window embeddings."""
    output.mkdir(parents=True, exist_ok=True)
    identity = checkpoint_identity(checkpoint)
    reference_signature = hashlib.sha256((reference / 'anchor_observations.csv').read_bytes()
                                         + (reference / 'unit_inventory.csv').read_bytes()).hexdigest()
    cache = output / 'neuron_features.npz'
    if cache.exists():
        with np.load(cache) as saved:
            if (str(saved['encoder_signature']) == identity['encoder_signature']
                    and str(saved['reference_signature']) == reference_signature):
                return pd.read_csv(output / 'feature_units.csv'), saved['features']
    observations = pd.read_csv(reference / 'anchor_observations.csv')
    inventory = pd.read_csv(reference / 'unit_inventory.csv')
    model, training, saved = load_model(checkpoint, device=device)
    del saved
    sampling = OmegaConf.create(training['sampling'])
    all_features, all_units = [], []
    for recording, pairs in observations.groupby('recording', sort=False):
        view = RecordingView(recording, selection_options(training['data']))
        try:
            key = (recording.split('/')[0], '/'.join(recording.split('/')[1:]))
            sums = np.zeros((view.n_units, model.dim), dtype=np.float64)
            counts = np.zeros(view.n_units, dtype=int)
            for _, part in pairs.groupby('pair', sort=True):
                row = part.iloc[0]
                pair = PairIndex(key, row.start_a_s, row.start_b_s, int(row.pair_seed))
                sample = sample_pair(view, pair, sampling, unit_dropout=True)
                np.testing.assert_array_equal(view.units.id.to_numpy()[sample.anchor_units], part.unit_id)
                np.testing.assert_array_equal(sample.window_a[sample.anchor_rows_a].sum(1), part.count_a)
                np.testing.assert_array_equal(sample.window_b[sample.anchor_rows_b].sum(1), part.count_b)
                for window, indices in [(sample.window_a, sample.anchor_rows_a),
                                        (sample.window_b, sample.anchor_rows_b)]:
                    embeddings = model.encode(torch.as_tensor(window, device=device))[indices]
                    embeddings = torch.nn.functional.normalize(embeddings, dim=-1).cpu().numpy()
                    sums[sample.anchor_units] += embeddings
                    counts[sample.anchor_units] += 1
            keep = counts > 0
            ids = view.units.id.to_numpy()[keep]
            units = inventory.loc[inventory.recording.eq(recording)].set_index('id').loc[ids].reset_index()
            units['n_views'] = counts[keep]
            all_features.append(sums[keep] / counts[keep, None])
            all_units.append(units)
        finally:
            view.close()
    units = pd.concat(all_units, ignore_index=True)
    features = np.concatenate(all_features)
    units.to_csv(output / 'feature_units.csv', index=False)
    np.savez_compressed(cache, features=features.astype(np.float32), encoder_signature=identity['encoder_signature'],
                        reference_signature=reference_signature)
    del model
    torch.cuda.empty_cache()
    return units, features.astype(np.float32)


def classifier(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight='balanced', max_iter=2000))


def evaluate_readouts(units, features, output, seed=27):
    """Nested CV within recordings; all observations of a test neuron stay held out."""
    result_rows, prediction_rows, eligibility_rows = [], [], []
    tasks = [('cell_type', 'label', ['D1', 'D2']), ('region', 'ccf_acronym', ['CP', 'ACB'])]
    for recording, group in units.groupby('recording', sort=False):
        for task, field, labels in tasks:
            selected = group.loc[group[field].isin(labels)]
            support = selected[field].value_counts().reindex(labels, fill_value=0)
            eligible = bool(support.min() >= 5)
            eligibility_rows.append(dict(recording=recording, task=task, class_0=labels[0], class_1=labels[1],
                                         n_class_0=support.iloc[0], n_class_1=support.iloc[1], eligible=eligible))
            if not eligible:
                continue
            y = selected[field].eq(labels[1]).to_numpy(int)
            index = selected.index.to_numpy()
            matrices = {name: values[index].astype(float) for name, values in features.items()}
            matrices['rate_only'] = np.log1p(selected[['firing_rate_hz']].to_numpy())
            outer = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(index, y))
            for method, x in matrices.items():
                probability = np.full(len(y), np.nan)
                assignments = np.full(len(y), -1)
                selected_c = np.full(len(y), np.nan)
                for fold, (train, test) in enumerate(outer):
                    inner = list(StratifiedKFold(3, shuffle=True, random_state=seed + fold + 1).split(train, y[train]))
                    scores = []
                    for c in [.01, .1, 1., 10.]:
                        inner_prediction = np.full(len(train), np.nan)
                        for fit, validation in inner:
                            predictor = classifier(c).fit(x[train[fit]], y[train[fit]])
                            inner_prediction[validation] = predictor.predict_proba(x[train[validation]])[:, 1]
                        scores.append(roc_auc_score(y[train], inner_prediction))
                    c = [.01, .1, 1., 10.][int(np.argmax(scores))]
                    predictor = classifier(c).fit(x[train], y[train])
                    probability[test] = predictor.predict_proba(x[test])[:, 1]
                    assignments[test], selected_c[test] = fold, c
                assert np.isfinite(probability).all() and (assignments >= 0).all()
                for position, (_, row) in enumerate(selected.iterrows()):
                    prediction_rows.append(dict(recording=recording, task=task, method=method,
                        unit_id=row.id, rate_group=row.rate_group, target=y[position],
                        probability=probability[position], fold=assignments[position], c=selected_c[position]))
                for rate_group in ['all', 'low', 'medium', 'high']:
                    mask = np.ones(len(y), bool) if rate_group == 'all' else selected.rate_group.eq(rate_group).to_numpy()
                    yy, pp = y[mask], probability[mask]
                    both = len(np.unique(yy)) == 2
                    result_rows.append(dict(recording=recording, task=task, method=method, rate_group=rate_group,
                        neurons=len(yy), class_0=int((yy == 0).sum()), class_1=int((yy == 1).sum()),
                        auc=roc_auc_score(yy, pp) if both else np.nan,
                        balanced_accuracy=balanced_accuracy_score(yy, pp >= .5) if both else np.nan))
    pd.DataFrame(eligibility_rows).to_csv(output / 'readout_eligibility.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'readout_predictions.csv', index=False)
    results = pd.DataFrame(result_rows)
    results.to_csv(output / 'biological_readouts.csv', index=False)
    paired_intervals(pd.DataFrame(prediction_rows), output, seed)
    return results


def paired_intervals(predictions, output, seed):
    """Conditional uncertainty from paired, class-stratified neuron resampling."""
    rng = np.random.default_rng(seed)
    rows = []
    for (recording, task), frame in predictions.groupby(['recording', 'task']):
        baseline = frame.query("method == 'baseline'").set_index('unit_id').sort_index()
        weighted = frame.query("method == 'weighted'").set_index('unit_id').loc[baseline.index]
        np.testing.assert_array_equal(baseline.target, weighted.target)
        np.testing.assert_array_equal(baseline.fold, weighted.fold)
        for group in ['all', 'low', 'medium', 'high']:
            mask = np.ones(len(baseline), bool) if group == 'all' else baseline.rate_group.eq(group).to_numpy()
            y, a, b = baseline.target.to_numpy()[mask], baseline.probability.to_numpy()[mask], weighted.probability.to_numpy()[mask]
            classes = [np.flatnonzero(y == label) for label in [0, 1]]
            if min(map(len, classes)) < 5:
                continue
            differences = []
            for _ in range(1000):
                indices = np.concatenate([rng.choice(indices, len(indices), replace=True) for indices in classes])
                differences.append(roc_auc_score(y[indices], b[indices]) - roc_auc_score(y[indices], a[indices]))
            low, high = np.quantile(differences, [.025, .975])
            rows.append(dict(recording=recording, task=task, rate_group=group, neurons=len(y),
                             auc_change=roc_auc_score(y, b) - roc_auc_score(y, a), ci_low=low, ci_high=high))
    pd.DataFrame(rows).to_csv(output / 'paired_readout_intervals.csv', index=False)
