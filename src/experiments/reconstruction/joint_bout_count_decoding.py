"""Whole-trial cross-validation of count readouts from frozen joint latents."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.joint_reward_probability import TrialMoments
from src.experiments.reconstruction.bout_count_decoding_plots import plot_results


TARGETS = ['spikes_after_offset', 'spikes_during_bout', 'licks_during_bout']


class CountMoments(TrialMoments):
    """Trial-level sufficient statistics for targets that vary across neurons."""
    def __init__(self, features, targets, device):
        super().__init__(features, device)
        self.target_mean = targets.mean(1)
        self.target_second = (targets ** 2).mean(1)
        self.cross = np.einsum('tnd,tnk->tdk', features.astype(float), targets) / targets.shape[1]

    def fit_counts(self, rows, strengths):
        mean, target_mean = self.mean[rows].mean(0), self.target_mean[rows].mean(0)
        covariance = self.second[rows].mean(0) - np.outer(mean, mean)
        scale = np.sqrt(np.maximum(np.diag(covariance), 1e-16))
        covariance = covariance / scale[:, None] / scale[None, :]
        eigenvalues, vectors = np.linalg.eigh(.5 * (covariance + covariance.T))
        if eigenvalues.min() < -1e-7:
            raise ValueError('Invalid feature covariance.')
        cross = (self.cross[rows].mean(0) - mean[:, None] * target_mean) / scale[:, None]
        projected = vectors.T @ cross
        weights = np.stack([vectors @ (projected / (np.maximum(eigenvalues, 0)[:, None] + a))
                            for a in strengths], axis=-1) / scale[:, None, None]
        intercept = target_mean[:, None] - np.einsum('d,dka->ka', mean, weights)
        return weights, intercept

    def losses(self, rows, weights, intercept):
        # Exact validation MSE for every alpha without materializing pair × alpha predictions.
        second, mean = self.second[rows].mean(0), self.mean[rows].mean(0)
        quadratic = np.einsum('dka,de,eka->ka', weights, second, weights)
        predicted_mean = np.einsum('d,dka->ka', mean, weights)
        cross = np.einsum('dka,dk->ka', weights, self.cross[rows].mean(0))
        return (quadratic + 2 * intercept * predicted_mean + intercept**2 - 2 * cross
                - 2 * intercept * self.target_mean[rows].mean(0)[:, None]
                + self.target_second[rows].mean(0)[:, None])


def splits(rows, trials, folds, cfg, blocked):
    splitter = KFold(folds, shuffle=False) if blocked else StratifiedKFold(folds, shuffle=True, random_state=int(cfg.seed))
    for a, b in splitter.split(rows, trials.condition.to_numpy()[rows]):
        train, test = rows[a], rows[b]
        if blocked:
            ids = trials.stored_trial_index.to_numpy()
            gap = abs(ids[train, None] - ids[test][None, :]).min(1)
            train = train[gap > int(cfg.purge_trials)]
        if len(train) < 40 or np.intersect1d(train, test).size:
            raise ValueError('Invalid trial split.')
        yield train, test


def baseline_predictions(y, trials, train, test):
    condition = trials.condition.to_numpy()
    duration = trials.bout_duration_s.to_numpy()
    means, timing = np.empty_like(y[test]), np.empty_like(y[test])
    for value in np.unique(condition):
        fit = train[condition[train] == value]
        local = np.flatnonzero(condition[test] == value)
        held = test[local]
        if not len(fit):
            raise ValueError('Training fold lacks a trial condition.')
        means[local] = y[fit].mean(0)
        # Training-only neuron/condition rates, scaled by the actual counting duration.
        for target, exposure in enumerate([3-duration, duration]):
            rates = y[fit, :, target].sum(0) / exposure[fit].sum()
            timing[local, :, target] = exposure[held, None] * rates
        # Lick count is trial-level: one condition-specific duration regression.
        design = np.column_stack([np.ones(len(fit)), duration[fit]])
        coefficients = np.linalg.lstsq(design, y[fit, 0, 2], rcond=None)[0]
        timing[local, :, 2] = (coefficients[0] + coefficients[1] * duration[held])[:, None]
    return means, timing


def correlation(y, p):
    return np.corrcoef(y.ravel(), p.ravel())[0, 1] if min(y.std(), p.std()) > 1e-10 else np.nan


def summarize(y, predictions, baseline, units, cfg, evaluation):
    rng = np.random.default_rng(int(cfg.seed))
    blocks = np.array_split(np.arange(len(y)), int(np.ceil(len(y) / cfg.bootstrap_block_trials)))
    samples = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
               for _ in range(int(cfg.bootstrap_samples))]
    records, neurons = [], []
    for model, p in predictions.items():
        for k, target in enumerate(TARGETS):
            observed, predicted = y[:, :, k], p[:, :, k]
            residual_y = observed - baseline[:, :, k]
            residual_p = predicted - baseline[:, :, k]
            # Resample chronological trial blocks, preserving the population within each trial.
            squared_error = ((observed-predicted)**2).sum(1)
            baseline_error = (residual_y**2).sum(1)
            sums, squares = observed.sum(1), (observed**2).sum(1)
            boot = np.array([1-squared_error[s].sum() / (squares[s].sum()-sums[s].sum()**2/(len(s)*len(units))) for s in samples])
            gain = np.array([1-squared_error[s].sum()/baseline_error[s].sum() for s in samples])
            records.append(dict(evaluation=evaluation, model=model, target=target,
                r2=r2_score(observed.ravel(), predicted.ravel()), pearson_r=correlation(observed, predicted),
                mae=np.abs(observed-predicted).mean(), r2_lower=np.quantile(boot,.025), r2_upper=np.quantile(boot,.975),
                improvement_over_condition_mean=1-squared_error.sum()/baseline_error.sum(),
                improvement_lower=np.quantile(gain,.025), improvement_upper=np.quantile(gain,.975),
                condition_residual_r=correlation(residual_y, residual_p),
                trial_mean_r2=r2_score(observed.mean(1), predicted.mean(1)),
                negative_prediction_fraction=(predicted < 0).mean()))
            if model != 'joint' or target == 'licks_during_bout':
                continue
            for j, unit in enumerate(units.itertuples()):
                active = int((observed[:,j] > 0).sum())
                eligible = active >= int(cfg.minimum_active_trials) and observed[:,j].std() > 0
                neurons.append(dict(evaluation=evaluation,target=target,unit_id=unit.id,cell_type=unit.label,
                    active_trials=active,eligible=eligible,r2=r2_score(observed[:,j],predicted[:,j]) if eligible else np.nan,
                    r=correlation(observed[:,j],predicted[:,j]) if eligible else np.nan,
                    condition_residual_r=correlation(residual_y[:,j],residual_p[:,j]) if eligible else np.nan,
                    improvement_over_condition_mean=(1-np.sum((observed[:,j]-predicted[:,j])**2)/np.sum(residual_y[:,j]**2)
                    if eligible else np.nan)))
    return records, neurons


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    trials = pd.read_csv(source / 'recordings/2024-12-10/trials.csv')
    all_units = pd.read_csv(source / 'recordings/2024-12-10/units.csv')
    selected = all_units.ccf_acronym.eq('CP').to_numpy()
    units = all_units.loc[selected].reset_index(drop=True)
    frame = pd.read_csv(source / 'latent_maps/cp_bout_counts/neuron_trial_counts.csv')
    index = pd.MultiIndex.from_product([trials.stored_trial_index, units.id], names=['stored_trial_index','unit_id'])
    frame = frame.set_index(['stored_trial_index','unit_id']).loc[index]
    y = frame[TARGETS].to_numpy(float).reshape(len(trials), len(units), len(TARGETS))
    np.testing.assert_array_equal(y[:,:,2], np.broadcast_to(y[:,:1,2],y[:,:,2].shape))
    if not np.isfinite(y).all() or frame.index.duplicated().any():
        raise ValueError('Invalid count alignment.')
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    identity, states = assemble_latents(source, checkpoint, trials, all_units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    joint = joint[:,selected]
    cfg.interpretation = ('Probes fit raw counts from full 256D frozen joint representations; one shared linear ridge readout per target. '
        'All neurons of each trial are held out together. Nested 5 outer/3 inner folds; standardization fitted within training folds. '
        'Blocked analysis holds out contiguous recording stretches and purges 5 neighboring original trial indices. '
        'Representation is fixed and saw most readout-test trials during unsupervised training; this is readout CV, not end-to-end unseen-trial validation. '
        'Targets include visible spikes, and model inputs contain bout onset/offset channels; these are representation-content tests, not hidden-spike forecasting or neural-only behavior decoding. '
        'No target filtering or count transform; predictions remain linear and unclipped. CI: 20-trial-block bootstrap of fixed OOF predictions, not refits or animal-level uncertainty.')
    OmegaConf.save(cfg, output / 'config.yaml')
    metric_rows, neuron_rows, prediction_tables, regularization = [], [], [], []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        moment = CountMoments(joint, y, cfg.device)
        print(f'{len(trials)} trials × {len(units)} CP neurons; preparing nested count readouts.', flush=True)
        # Check analytic fitting and validation against a direct ridge implementation.
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        rows, test = np.arange(8), np.arange(8,11)
        reference = make_pipeline(StandardScaler(), Ridge(alpha=8*len(units)*.1))
        reference.fit(joint[rows].reshape(-1,256).astype(float), y[rows].reshape(-1,3))
        w,b = moment.fit_counts(rows,[.1])
        direct = joint[test] @ w[:,:,0] + b[:,0]
        np.testing.assert_allclose(direct.reshape(-1,3), reference.predict(joint[test].reshape(-1,256).astype(float)), atol=1e-7)
        np.testing.assert_allclose(moment.losses(test,w,b)[:,0], ((direct-y[test])**2).mean((0,1)), atol=1e-8)
        for evaluation, blocked in [('trial_cv',False), ('time_block_cv',True)]:
            prediction = {name: np.full_like(y,np.nan) for name in ['joint','condition_mean','condition_duration']}
            fold_ids = np.full(len(y),-1)
            for fold,(train,test) in enumerate(splits(np.arange(len(y)),trials,int(cfg.outer_folds),cfg,blocked)):
                losses = np.zeros((len(TARGETS),len(cfg.ridge_strengths)))
                for fit,validation in splits(train,trials,int(cfg.inner_folds),cfg,blocked):
                    w,b = moment.fit_counts(fit,cfg.ridge_strengths)
                    losses += moment.losses(validation,w,b)*len(validation)
                best = losses.argmin(1)
                w,b = moment.fit_counts(train,cfg.ridge_strengths)
                weights = np.column_stack([w[:,k,best[k]] for k in range(3)])
                intercept = np.array([b[k,best[k]] for k in range(3)])
                prediction['joint'][test] = joint[test] @ weights + intercept
                prediction['condition_mean'][test],prediction['condition_duration'][test] = baseline_predictions(y,trials,train,test)
                fold_ids[test] = fold
                regularization.extend(dict(evaluation=evaluation,fold=fold,target=target,alpha=cfg.ridge_strengths[int(best[k])],
                    train_trials=len(train),test_trials=len(test)) for k,target in enumerate(TARGETS))
                print(f'{evaluation}: fold {fold+1}/{cfg.outer_folds} complete.', flush=True)
            if not all(np.isfinite(p).all() for p in prediction.values()) or (fold_ids<0).any():
                raise ValueError('Missing held-out predictions.')
            metrics, neurons = summarize(y,prediction,prediction['condition_mean'],units,cfg,evaluation)
            metric_rows.extend(metrics); neuron_rows.extend(neurons)
            table = frame.reset_index()[TARGETS+['stored_trial_index','unit_id']].copy()
            table['evaluation'] = evaluation
            table['fold'] = np.repeat(fold_ids,len(units))
            for name,p in prediction.items():
                for k,target in enumerate(TARGETS):
                    table[name+'_'+target] = p[:,:,k].ravel()
            prediction_tables.append(table)
    metrics = pd.DataFrame(metric_rows)
    neurons = pd.DataFrame(neuron_rows)
    predictions = pd.concat(prediction_tables,ignore_index=True)
    metrics.to_csv(output/'metrics.csv',index=False)
    neurons.to_csv(output/'per_neuron_metrics.csv',index=False)
    predictions.to_csv(output/'held_out_predictions.csv',index=False)
    pd.DataFrame(regularization).to_csv(output/'selected_regularization.csv',index=False)
    plot_results(metrics,predictions,neurons,output,cfg)
    print(metrics[['evaluation','model','target','r2','pearson_r','improvement_over_condition_mean','condition_residual_r']].round(4).to_string(index=False),flush=True)
    print(output.resolve(),flush=True)
