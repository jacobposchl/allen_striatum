"""A duration-only linear direction, evaluated on held-out neuron–trial pairs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.metrics import r2_score, mean_squared_error, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


def fit_directions(x, y, strengths):
    """Standardize on fitting rows; ridge minimizes mean squared error + α‖w‖²."""
    x = x.astype(np.float64)
    mean, scale = x.mean(0), x.std(0)
    scale = np.maximum(scale, 1e-8)
    x = (x - mean) / scale
    target_mean = float(y.mean())
    covariance = x.T @ x / len(x)
    cross = x.T @ (y - target_mean) / len(x)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    projected = eigenvectors.T @ cross
    weights = np.stack([eigenvectors @ (projected / (np.maximum(eigenvalues, 0) + alpha))
                        for alpha in strengths], axis=1) / scale[:, None]
    return weights, target_mean - mean @ weights


def run(cfg):
    torch.set_num_threads(cfg.cpu_threads)
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    trials, units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    duration = trials.bout_duration_s.to_numpy(float)
    reward = trials.condition.str.endswith('reward').to_numpy(int)
    train = np.flatnonzero(trials.split.eq('train'))
    held = np.flatnonzero(trials.split.eq('validation'))
    if not np.isfinite(joint).all() or not np.isfinite(duration).all():
        raise ValueError('Nonfinite representation or duration.')
    n_units = len(units)
    strengths = np.array(cfg.ridge_strengths)
    cv_predictions = np.full((len(train), n_units, len(strengths)), np.nan)
    fold_id = np.full(len(trials), -1)
    print(f'Epoch {checkpoint["epoch"]}: {len(train)} train / {len(held)} validation trials, {n_units} neurons.', flush=True)
    with threadpool_limits(limits=cfg.cpu_threads):
        folds = GroupKFold(n_splits=cfg.folds).split(train, groups=trials.iloc[train].time_segment)
        for fold, (fit_local, test_local) in enumerate(folds):
            fit, test = train[fit_local], train[test_local]
            if np.intersect1d(fit, held).size or np.intersect1d(test, held).size:
                raise ValueError('Held-out trial entered probe selection.')
            weights, intercepts = fit_directions(joint[fit].reshape(-1, joint.shape[-1]),
                                                np.repeat(duration[fit], n_units), strengths)
            cv_predictions[test_local] = joint[test] @ weights + intercepts
            fold_id[test] = fold
            print(f'Completed inner time-block fold {fold + 1}/{cfg.folds}', flush=True)
        cv_mse = ((cv_predictions - duration[train, None, None]) ** 2).mean((0, 1))
        if not np.isfinite(cv_mse).all():
            raise ValueError('Incomplete inner validation predictions.')
        best = int(np.argmin(cv_mse))
        weights, intercepts = fit_directions(joint[train].reshape(-1, joint.shape[-1]),
                                            np.repeat(duration[train], n_units), [strengths[best]])
        predicted = (joint @ weights + intercepts)[..., 0]
    pd.DataFrame({'alpha': strengths, 'inner_cv_pair_mse_s2': cv_mse}).to_csv(output / 'regularization_selection.csv', index=False)
    pd.DataFrame({'dimension': np.arange(len(weights)), 'weight': weights[:, 0],
                  'intercept': intercepts[0]}).to_csv(output / 'duration_direction.csv', index=False)
    # Outcome labels choose only direction orientation using training out-of-fold scores.
    # No outcome probe is fit on the 256D representation.
    oof_trial = cv_predictions[:, :, best].mean(1)
    sign = 1 if roc_auc_score(reward[train], oof_trial) >= .5 else -1
    actual_sign = 1 if roc_auc_score(reward[train], duration[train]) >= .5 else -1
    trial_prediction = predicted.mean(1)
    records = []
    for level, y, prediction, outcome in [
        ('neuron_trial', np.repeat(duration[held], n_units), predicted[held].ravel(), np.repeat(reward[held], n_units)),
        ('trial_mean', duration[held], trial_prediction[held], reward[held])]:
        records.append(dict(level=level, samples=len(y), duration_r2=r2_score(y, prediction),
                            duration_pearson_r=np.corrcoef(y, prediction)[0, 1],
                            duration_rmse_s=np.sqrt(mean_squared_error(y, prediction)),
                            outcome_auc=roc_auc_score(outcome, sign * prediction)))
    metrics = pd.DataFrame(records)
    metrics['actual_duration_outcome_auc'] = roc_auc_score(reward[held], actual_sign * duration[held])
    metrics['alpha'] = strengths[best]
    metrics.to_csv(output / 'metrics.csv', index=False)
    per_neuron = []
    for n, unit in enumerate(units.itertuples()):
        per_neuron.append(dict(unit_id=unit.id, duration_r2=r2_score(duration[held], predicted[held, n]),
                               outcome_auc=roc_auc_score(reward[held], sign * predicted[held, n])))
    pd.DataFrame(per_neuron).to_csv(output / 'neuron_scores.csv', index=False)
    trial_output = trials[['stored_trial_index', 'condition', 'split', 'time_segment', 'bout_duration_s']].copy()
    trial_output['predicted_duration_s'] = trial_prediction
    trial_output['inner_fold'] = fold_id
    trial_output['oof_predicted_duration_s'] = np.nan
    trial_output.loc[train, 'oof_predicted_duration_s'] = oof_trial
    trial_output.to_csv(output / 'trial_predictions.csv', index=False)
    plot_results(duration[held], trial_prediction[held], reward[held], sign, actual_sign,
                 metrics, output, cfg)
    print(metrics.to_string(index=False), flush=True)
    print(f'Outcome orientation: {sign:+d}; checkpoint includes bout event inputs: {checkpoint["config"]["backbone"]["model"].get("use_bout_events")}', flush=True)
    print(output.resolve(), flush=True)


def plot_results(duration, prediction, reward, sign, actual_sign, metrics, output, cfg):
    summary = metrics.set_index('level').loc['trial_mean']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    colors = {0: '#e69f00', 1: '#009e73'}
    for value, label in [(0, 'Omission'), (1, 'Reward')]:
        selected = reward == value
        axes[0].scatter(duration[selected], prediction[selected], color=colors[value], s=25, alpha=.85, label=label)
        jitter = np.random.default_rng(cfg.seed + value).uniform(-.16, .16, selected.sum())
        axes[1].scatter(value + jitter, prediction[selected], color=colors[value], s=25, alpha=.85)
        axes[1].plot([value-.2, value+.2], [np.median(prediction[selected])]*2, color='black', lw=2)
    limits = [min(0, duration.min(), prediction.min()), max(duration.max(), prediction.max()) * 1.05]
    axes[0].plot(limits, limits, '--', color='.5', lw=1)
    axes[0].set(xlim=limits, ylim=limits, xlabel='Observed bout duration (s)', ylabel='Predicted bout duration (s)',
                title=f'Duration prediction · R² = {summary.duration_r2:.3f}')
    axes[0].legend(frameon=False)
    axes[1].set(xticks=[0, 1], xticklabels=['Omission', 'Reward'], ylabel='Duration direction score (s)',
                title='Same direction, colored by outcome')
    for score, label, color in [(sign * prediction, 'Learned duration direction', '#237e9a'),
                                (actual_sign * duration, 'Observed bout duration', '.45')]:
        fpr, tpr, _ = roc_curve(reward, score)
        axes[2].plot(fpr, tpr, color=color, label=f'{label}\nAUC = {roc_auc_score(reward, score):.3f}')
    axes[2].plot([0, 1], [0, 1], '--', color='.7', lw=1)
    axes[2].set(xlim=(0, 1), ylim=(0, 1), xlabel='False positive rate', ylabel='True positive rate',
                title='Reward versus omission')
    axes[2].legend(frameon=False, loc='lower right', fontsize=9)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'Non-repulsion joint representation · Duration-only linear probe\n{len(duration)} held-out trials · one point per trial, averaged across neurons', fontsize=14)
    fig.savefig(output / 'duration_probe_outcome_transfer.png', dpi=cfg.dpi)
    plt.close(fig)
