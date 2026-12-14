"""Nested group-held-out linear decoding of observed neuron response differences."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

KEYS = ['recording_id', 'source_unit_row']


def targets(cfg, units, output):
    source = Path(cfg.response_source)
    response_cfg = OmegaConf.load(source/'config.yaml')
    trials = pd.read_csv(Path(response_cfg.behavior_source)/'neural_trials.csv', float_precision='round_trip')
    names = [f'{side}_{window}' for window in cfg.windows for side in ['ipsi', 'contra']]
    y = np.full((len(units), len(names)), np.nan)
    halves = np.full((int(response_cfg.split_repeats), 2, *y.shape), np.nan)
    support = []
    for recording, group in units.groupby('recording_id'):
        for wi, window in enumerate(cfg.windows):
            local = trials.loc[trials.recording_id.eq(recording) & trials.window.eq(window)]
            with np.load(source/'cache'/f'{recording}_{window}.npz') as cache:
                np.testing.assert_array_equal(local.stored_trial_index, cache['stored_trial_index'])
                positions = pd.Index(cache['source_unit_row']).get_indexer(group.source_unit_row)
                if (positions < 0).any():
                    raise ValueError('Embedding neuron absent from response cache')
                changes = cache['response_hz'][:, positions]-cache['baseline_hz'][:, positions]
                splits = cache['split_masks']
            positive = local.positive_rpe.to_numpy() > 0
            negative = local.negative_rpe_magnitude.to_numpy() > 0
            assert not np.any(positive & negative)
            for hemisphere in group.hemisphere.unique():
                if hemisphere not in ['Left', 'Right']:
                    raise ValueError('Unknown hemisphere')
                neurons = group.hemisphere.eq(hemisphere).to_numpy()
                indices = group.index[neurons]
                ipsi = local.animal_response.to_numpy() == (0 if hemisphere == 'Left' else 1)
                for si, (side, mask) in enumerate([('ipsi', ipsi), ('contra', ~ipsi)]):
                    pos, neg = mask & positive, mask & negative
                    support.append(dict(recording_id=recording, hemisphere=hemisphere, side=side,
                                        window=window, positive_trials=pos.sum(), negative_trials=neg.sum(),
                                        zero_rpe_trials=(mask & ~positive & ~negative).sum()))
                    if min(pos.sum(), neg.sum()) < cfg.minimum_trials_per_sign:
                        raise ValueError(f'Insufficient sign-specific trials: {recording}, {side}')
                    j = 2*wi+si
                    y[indices, j] = changes[pos][:, neurons].mean(axis=0)-changes[neg][:, neurons].mean(axis=0)
                    for repeat, split in enumerate(splits):
                        for h, partition in enumerate([split, ~split]):
                            if min((pos & partition).sum(), (neg & partition).sum()) == 0:
                                raise ValueError('A trial half has no RPE-sign support')
                            halves[repeat, h, indices, j] = (
                                changes[pos & partition][:, neurons].mean(axis=0)
                                - changes[neg & partition][:, neurons].mean(axis=0))
    if not np.isfinite(y).all() or not np.isfinite(halves).all():
        raise ValueError('Nonfinite response targets')
    frame = units.copy()
    for j, name in enumerate(names):
        frame[name+'_hz'] = y[:, j]
    frame.to_csv(output/'neuron_targets.csv', index=False)
    pd.DataFrame(support).to_csv(output/'trial_support.csv', index=False)
    reliability = []
    for repeat in range(len(halves)):
        for j, name in enumerate(names):
            for recording in ['all', *sorted(units.recording_id.unique())]:
                mask = np.ones(len(units), bool) if recording == 'all' else units.recording_id.eq(recording).to_numpy()
                a, b = halves[repeat, :, mask, j].T
                reliability.append(dict(target=name, repeat=repeat, recording_id=recording,
                                        neurons=mask.sum(), pearson_r=correlation(a, b),
                                        spearman_rho=correlation(a, b, rank=True)))
    pd.DataFrame(reliability).to_csv(output/'target_split_reliability.csv', index=False)
    return y, names


def correlation(a, b, rank=False):
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float((spearmanr if rank else pearsonr)(a, b).statistic)


def ridge_path(x, y, train, test, alphas):
    """Training-only standardization and intercept; one SVD for the penalty grid."""
    scaler = StandardScaler().fit(x[train])
    a, b = scaler.transform(x[train]), scaler.transform(x[test])
    center = y[train].mean(axis=0)
    u, singular, vt = np.linalg.svd(a, full_matrices=False)
    projected = u.T @ (y[train]-center)
    return np.array([((b @ vt.T)*(singular/(singular**2+alpha))) @ projected + center
                     for alpha in alphas])


def nested_predictions(x, y, groups, alphas):
    predicted = np.full_like(y, np.nan)
    baseline = np.full_like(y, np.nan)
    selected = []
    for held_out in sorted(np.unique(groups)):
        train, test = np.flatnonzero(groups != held_out), np.flatnonzero(groups == held_out)
        losses = []
        for inner in sorted(np.unique(groups[train])):
            inner_train = train[groups[train] != inner]
            inner_test = train[groups[train] == inner]
            assert not set(groups[inner_train]) & set(groups[inner_test])
            path = ridge_path(x, y, inner_train, inner_test, alphas)
            losses.append(((path-y[inner_test])**2).mean(axis=1))
        # Give each held-out inner group equal weight, regardless of its neuron count.
        loss = np.mean(losses, axis=0)
        best = loss.argmin(axis=0)
        path = ridge_path(x, y, train, test, alphas)
        predicted[test] = np.column_stack([path[index, :, j] for j, index in enumerate(best)])
        baseline[test] = y[train].mean(axis=0)
        # Independent library fit validates the custom multi-penalty prediction path.
        scaler = StandardScaler().fit(x[train])
        fitted = Ridge(alpha=np.asarray(alphas)[best], solver='svd').fit(scaler.transform(x[train]), y[train])
        np.testing.assert_allclose(predicted[test], fitted.predict(scaler.transform(x[test])), atol=1e-8, rtol=1e-7)
        selected.extend(dict(held_out=str(held_out), target_index=j, alpha=float(alphas[index]),
                             inner_group_mse=float(loss[index, j]), train_neurons=len(train), test_neurons=len(test))
                        for j, index in enumerate(best))
    if not np.isfinite(predicted).all():
        raise ValueError('Every neuron must receive a held-out prediction')
    return predicted, baseline, selected


def scores(frame):
    y, p, b = (frame[col].to_numpy() for col in ['observed_hz', 'predicted_hz', 'training_mean_hz'])
    error = np.sum((y-p)**2)
    denominator = np.sum((y-b)**2)
    total = np.sum((y-y.mean())**2)
    centered = frame[['observed_hz', 'predicted_hz']]-frame.groupby('recording_id')[['observed_hz', 'predicted_hz']].transform('mean')
    return dict(neurons=len(y), predictive_r2=1-error/denominator if denominator > 0 else np.nan,
                conventional_r2=1-error/total if total > 0 else np.nan, rmse_hz=np.sqrt(error/len(y)),
                pearson_r=correlation(y, p), spearman_rho=correlation(y, p, rank=True),
                within_session_pearson_r=correlation(centered.observed_hz, centered.predicted_hz))


def run(cfg):
    output, run_dir = Path(cfg.output).resolve(), Path(cfg.run_dir)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output/'config.yaml', resolve=True)
    units = pd.read_csv(run_dir/'identity_analysis/unit_metadata.csv', dtype={'animal': str})
    if units.duplicated(KEYS).any():
        raise ValueError('Duplicate neuron keys')
    rates = pd.read_csv(Path(cfg.response_source)/'units.csv')[KEYS+['behavior_rate_hz']]
    units = units.merge(rates, on=KEYS, how='left', validate='one_to_one')
    if not np.isfinite(units.behavior_rate_hz).all():
        raise ValueError('Missing firing rates')
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        y, names = targets(cfg, units, output)
        print(f'Targets: {len(units)} neurons, {units.recording_id.nunique()} sessions, {units.animal.nunique()} animals', flush=True)
        features = [('rate_only', -1, np.log1p(units.behavior_rate_hz.to_numpy())[:, None])]
        for epoch in cfg.epochs:
            folder = run_dir/('identity_analysis' if epoch == 10 else f'epoch_umaps/epoch_{epoch:04d}')
            metadata = pd.read_csv(folder/'unit_metadata.csv', dtype={'animal': str})
            pd.testing.assert_frame_equal(units[KEYS], metadata[KEYS])
            with np.load(folder/'neuron_embeddings.npz') as saved:
                x = saved['trained'].astype(float)
            if x.shape != (len(units), 128) or not np.isfinite(x).all():
                raise ValueError('Unexpected embedding array')
            features.append(('nuclr', int(epoch), x))
        predictions, tuning = [], []
        for scheme, column in [('session', 'recording_id'), ('animal', 'animal')]:
            groups = units[column].to_numpy(str)
            for model, epoch, x in features:
                predicted, mean, selected = nested_predictions(x, y, groups, list(cfg.alphas))
                for row in selected:
                    row.update(scheme=scheme, model=model, epoch=epoch, target=names[row.pop('target_index')])
                tuning.extend(selected)
                for j, target in enumerate(names):
                    frame = units[KEYS+['animal']].copy()
                    frame['scheme'], frame['model'], frame['epoch'], frame['target'] = scheme, model, epoch, target
                    frame['held_out'] = groups
                    frame['observed_hz'], frame['predicted_hz'], frame['training_mean_hz'] = y[:, j], predicted[:, j], mean[:, j]
                    predictions.append(frame)
                print(f'{scheme} held out: {model}, epoch {epoch} complete', flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(output/'held_out_predictions.csv', index=False)
    pd.DataFrame(tuning).to_csv(output/'decoder_tuning.csv', index=False)
    keys = ['scheme', 'model', 'epoch', 'target']
    summary = pd.DataFrame([dict(zip(keys, key), **scores(frame)) for key, frame in predictions.groupby(keys)])
    folds = pd.DataFrame([dict(zip(keys+['held_out'], key), **scores(frame))
                          for key, frame in predictions.groupby(keys+['held_out'])])
    summary.to_csv(output/'decoding_summary.csv', index=False)
    folds.to_csv(output/'held_out_group_scores.csv', index=False)
    from src.experiments.tuning.nuclr_rpe_response_decoder_plot import plot
    plot(summary, predictions, folds, output)
    print(summary.to_string(index=False), flush=True)
    print(f'Saved {output}', flush=True)
