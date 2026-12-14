"""Nested, probability-block-held-out readouts of a frozen joint representation."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, mean_absolute_error, balanced_accuracy_score
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.reward_probability_plots import plot_results


MODELS = ['task', 'context', 'trial_latent', 'joint_mean', 'joint_shared', 'context_joint']
SIDES = ['left', 'right']


class TrialMoments:
    """Sufficient statistics keep trials equally weighted in a shared pairwise probe."""
    def __init__(self, features, device):
        if features.ndim == 2:
            features = features[:, None, :]
        self.features = features
        self.mean = features.astype(float).mean(1)
        self.second = np.empty((len(features), features.shape[-1], features.shape[-1]), dtype=float)
        # Compute moments once; nested ridge fits do not repeatedly flatten all pairs.
        for start in range(0, len(features), 32):
            x = torch.as_tensor(features[start:start + 32], dtype=torch.float64, device=device)
            self.second[start:start + len(x)] = (x.transpose(1, 2) @ x / x.shape[1]).cpu().numpy()

    def fit(self, y, rows, strengths):
        mean = self.mean[rows].mean(0)
        covariance = self.second[rows].mean(0) - np.outer(mean, mean)
        scale = np.sqrt(np.maximum(np.diag(covariance), 1e-16))
        covariance = covariance / scale[:, None] / scale[None, :]
        covariance = .5 * (covariance + covariance.T)
        target_mean = y[rows].mean(0)
        cross = (self.mean[rows] - mean).T @ (y[rows] - target_mean) / len(rows)
        cross /= scale[:, None]
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues.min() < -1e-7:
            raise ValueError('Invalid covariance matrix.')
        projected = eigenvectors.T @ cross
        weights = np.stack([eigenvectors @ (projected / (np.maximum(eigenvalues, 0)[:, None] + alpha))
            for alpha in strengths], axis=-1) / scale[:, None, None]
        intercept = target_mean[:, None] - np.einsum('d,dka->ka', mean, weights)
        return weights, intercept


def blocked_splits(candidates, groups, trial_ids, n_splits, purge):
    for local_train, local_test in GroupKFold(n_splits=n_splits).split(candidates, groups=groups[candidates]):
        train, test = candidates[local_train], candidates[local_test]
        gap = np.abs(trial_ids[train, None] - trial_ids[test][None, :]).min(1)
        train = train[gap > purge]
        if len(train) < 40 or np.intersect1d(groups[train], groups[test]).size:
            raise ValueError('Insufficient training data or shared probability blocks.')
        yield train, test


def nested_fit(moment, y, train, test, groups, trial_ids, cfg, shuffled=False):
    strengths = np.asarray(cfg.ridge_strengths, dtype=float)
    losses = np.zeros((2, len(strengths)))
    inner = ([(train[a], train[b]) for a, b in KFold(n_splits=int(cfg.inner_folds), shuffle=True,
              random_state=int(cfg.seed)).split(train)] if shuffled else
             blocked_splits(train, groups, trial_ids, int(cfg.inner_folds), int(cfg.purge_trials)))
    for fit, validation in inner:
        weights, intercepts = moment.fit(y, fit, strengths)
        predictions = np.einsum('td,dka->tka', moment.mean[validation], weights) + intercepts
        losses += ((predictions - y[validation, :, None]) ** 2).sum(0)
    best = losses.argmin(1)
    weights, intercepts = moment.fit(y, train, strengths)
    chosen_weights = np.column_stack([weights[:, side, best[side]] for side in range(2)])
    chosen_intercepts = np.array([intercepts[side, best[side]] for side in range(2)])
    prediction = moment.mean[test] @ chosen_weights + chosen_intercepts
    return prediction, chosen_weights, chosen_intercepts, strengths[best]


def metric(y, prediction):
    nearest = np.array([.1, .4, .7])[np.abs(prediction[:, None] - np.array([.1, .4, .7])).argmin(1)]
    return dict(r2=r2_score(y, prediction), mae=mean_absolute_error(y, prediction),
        pearson_r=np.corrcoef(y, prediction)[0, 1] if prediction.std() > 1e-12 else np.nan,
        balanced_accuracy=balanced_accuracy_score(np.round(y * 10).astype(int), np.round(nearest * 10).astype(int)))


def summarize(predictions, groups, cfg, output):
    records, gains = [], []
    rng = np.random.default_rng(int(cfg.seed))
    for evaluation, frame in predictions.groupby('evaluation', sort=False):
        trial_rows = np.sort(frame.trial_row.unique())
        local_groups = groups[trial_rows]
        blocks = [np.flatnonzero(local_groups == block) for block in np.unique(local_groups)]
        samples = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
                   for _ in range(int(cfg.bootstrap_samples))]
        for side in SIDES:
            subset = frame[frame.side.eq(side)]
            truth = subset.drop_duplicates('trial_row').set_index('trial_row').loc[trial_rows, 'observed'].to_numpy()
            wide = subset.pivot(index='trial_row', columns='model', values='prediction').loc[trial_rows]
            bootstrap = {}
            for model in wide:
                p = wide[model].to_numpy()
                values = np.array([r2_score(truth[s], p[s]) for s in samples if np.var(truth[s]) > 1e-12])
                bootstrap[model] = values
                records.append(dict(evaluation=evaluation, side=side, model=model, trials=len(truth),
                    **metric(truth, p), r2_lower=np.quantile(values, .025), r2_upper=np.quantile(values, .975)))
            delta = bootstrap['context_joint'] - bootstrap['context']
            gains.append(dict(evaluation=evaluation, side=side,
                r2_gain=r2_score(truth, wide.context_joint) - r2_score(truth, wide.context),
                lower=np.quantile(delta, .025), upper=np.quantile(delta, .975)))
    summary = pd.DataFrame(records)
    summary.to_csv(output / 'metrics.csv', index=False)
    pd.DataFrame(gains).to_csv(output / 'increment_beyond_context.csv', index=False)
    return summary


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    trials, units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    ids = trials.stored_trial_index.to_numpy()
    if trials.stored_trial_index.duplicated().any() or not np.all(np.diff(ids) > 0):
        raise ValueError('Trials must be unique and chronological.')
    y = trials[['reward_probabilityL', 'reward_probabilityR']].to_numpy(float)
    if not np.isfinite(y).all() or not np.isin(np.round(y, 6), [.1, .4, .7]).all():
        raise ValueError('Unexpected scheduled probability levels.')
    groups = np.r_[True, np.any(y[1:] != y[:-1], axis=1)].cumsum() - 1
    right = trials.condition.str.startswith('right').to_numpy(float)
    reward = trials.condition.str.endswith('reward').to_numpy(float)
    task = np.column_stack([right, reward, right * reward])
    time = trials.onset_s.to_numpy(float) / 60
    context = np.column_stack([task, np.log1p(trials.bout_duration_s),
        trials.onset_s - trials.goCue_start_time, time, time ** 2, time ** 3])
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    selected = units.ccf_acronym.eq(cfg.region).to_numpy()
    selected_units = units.loc[selected].reset_index(drop=True)
    joint = joint[:, selected]
    if not selected.any() or not all(np.isfinite(x).all() for x in [joint, context, states]):
        raise ValueError('Invalid region selection or nonfinite inputs.')
    features = dict(task=task, context=context, trial_latent=states, joint_mean=joint.mean(1), joint_shared=joint,
        context_joint=np.concatenate([joint, np.broadcast_to(context[:, None, :], (len(trials), joint.shape[1], context.shape[1]))], axis=-1))
    cfg.interpretation = ('Frozen non-repulsion representation; no task-probability labels used to fit reconstruction. '
        'Primary: nested whole-probability-block readout CV, 5-trial purge. Representation saw most readout-test trials unlabeled. '
        'Sensitivity: original reconstruction validation trials, which also selected the checkpoint. '
        'Shuffled-trial CV: within-block interpolation diagnostic; neighboring trials can appear in train and test. '
        'No neuron-trial pair counted as an independent trial. Bootstrap intervals resample probability blocks of fixed OOF predictions; '
        'not animal-level intervals or uncertainty from refitting the representation. Targets are scheduled baiting probabilities, not subjective values.')
    cfg.context_columns = ['right_choice', 'reward', 'choice_x_reward', 'log1p_bout_duration', 'reaction_time', 'minutes', 'minutes_squared', 'minutes_cubed']
    OmegaConf.save(cfg, output / 'config.yaml')
    print(f'{len(trials)} trials, {len(selected_units)} {cfg.region} neurons, {len(np.unique(groups))} probability runs.', flush=True)
    print('Probability combinations:\n' + trials.groupby(['reward_probabilityL', 'reward_probabilityR']).size().to_string(), flush=True)
    outer = list(blocked_splits(np.arange(len(trials)), groups, ids, int(cfg.outer_folds), int(cfg.purge_trials)))
    original = [(np.flatnonzero(trials.split.eq('train')), np.flatnonzero(trials.split.eq('validation')))]
    shuffled = list(KFold(n_splits=int(cfg.outer_folds), shuffle=True, random_state=int(cfg.seed)).split(trials))
    predictions, choices, splits, neuron_metrics = [], [], [], []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for model in MODELS:
            print(f'Preparing {model}', flush=True)
            moments = TrialMoments(features[model], cfg.device)
            # Verify sufficient statistics against direct moments for a small trial subset.
            sample = moments.features[:3].astype(float).reshape(-1, moments.features.shape[-1])
            np.testing.assert_allclose(moments.mean[:3].mean(0), sample.mean(0), atol=1e-10)
            np.testing.assert_allclose(moments.second[:3].mean(0), sample.T @ sample / len(sample), atol=1e-9)
            for evaluation, folds in [('probability_block_cv', outer), ('original_validation', original), ('shuffled_trial_cv', shuffled)]:
                pair_prediction = np.full((len(trials), len(selected_units), 2), np.nan)
                for fold, (train, test) in enumerate(folds):
                    p, weights, intercepts, strengths = nested_fit(moments, y, train, test, groups, ids, cfg,
                        shuffled=evaluation == 'shuffled_trial_cv')
                    if model == 'joint_shared':
                        pair_prediction[test] = joint[test] @ weights + intercepts
                        np.testing.assert_allclose(pair_prediction[test].mean(1), p, atol=1e-7)
                    for side_index, side in enumerate(SIDES):
                        choices.append(dict(evaluation=evaluation, model=model, fold=fold, side=side, alpha=strengths[side_index]))
                        for row, value in zip(test, p[:, side_index]):
                            predictions.append(dict(evaluation=evaluation, model=model, fold=fold, trial_row=row,
                                stored_trial_index=ids[row], block=groups[row], side=side, observed=y[row, side_index], prediction=value))
                            if model == MODELS[0]:
                                predictions.append(dict(evaluation=evaluation, model='constant', fold=fold, trial_row=row,
                                    stored_trial_index=ids[row], block=groups[row], side=side, observed=y[row, side_index], prediction=y[train, side_index].mean()))
                    if model == MODELS[0]:
                        splits.append(dict(evaluation=evaluation, fold=fold, train_trials=len(train), test_trials=len(test),
                            train_blocks=len(np.unique(groups[train])), test_blocks=len(np.unique(groups[test]))))
                    print(f'  {evaluation} fold {fold + 1}/{len(folds)} complete', flush=True)
                if model == 'joint_shared':
                    valid = np.flatnonzero(np.isfinite(pair_prediction).all((1, 2)))
                    for unit_index, unit in enumerate(selected_units.itertuples()):
                        for side_index, side in enumerate(SIDES):
                            neuron_metrics.append(dict(evaluation=evaluation, unit_id=unit.id, cell_type=unit.label, side=side,
                                **metric(y[valid, side_index], pair_prediction[valid, unit_index, side_index])))
                    if evaluation == 'probability_block_cv':
                        for side_index, side in enumerate(SIDES):
                            table = pd.DataFrame(pair_prediction[:, :, side_index], columns=selected_units.id.astype(str))
                            table.insert(0, 'stored_trial_index', ids)
                            table.to_csv(output / f'per_neuron_{side}_oof_predictions.csv', index=False)
            del moments
    predictions = pd.DataFrame(predictions)
    predictions.to_csv(output / 'trial_predictions.csv', index=False)
    pd.DataFrame(choices).to_csv(output / 'selected_regularization.csv', index=False)
    pd.DataFrame(splits).to_csv(output / 'fold_support.csv', index=False)
    neuron_metrics = pd.DataFrame(neuron_metrics)
    neuron_metrics.to_csv(output / 'neuron_metrics.csv', index=False)
    metadata = trials[['stored_trial_index', 'condition', 'split', 'onset_s', 'bout_duration_s', 'reward_probabilityL', 'reward_probabilityR']].copy()
    metadata['probability_block'] = groups
    metadata.to_csv(output / 'trial_metadata.csv', index=False)
    summary = summarize(predictions, groups, cfg, output)
    plot_results(summary, predictions, neuron_metrics, trials, output, cfg)
    print(summary[['evaluation', 'side', 'model', 'r2', 'r2_lower', 'r2_upper', 'balanced_accuracy']].to_string(index=False), flush=True)
    print(output.resolve(), flush=True)
