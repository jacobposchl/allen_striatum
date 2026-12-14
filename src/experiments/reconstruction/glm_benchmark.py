"""Train-only GLM selection and matched masked-bin evaluation on December 10."""
from pathlib import Path
import itertools
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.pooled_data import load_cached, response_masks
from src.experiments.reconstruction.glm_benchmark_features import (
    behavioral_signals, base_features, population_scores, population_design)
from src.experiments.reconstruction.glm_benchmark_fit import fit_predict


def prepare(cfg):
    source = Path(cfg.source)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    original = OmegaConf.create(checkpoint['config'])
    record = load_cached(original, source)[checkpoint['recording']]
    trials, units = record['trials'], record['units']
    identity, states = assemble_latents(source, checkpoint, trials, units)
    _, reconstruction = decoder_features(checkpoint, identity, states, cfg)
    arrays = {name: record[name].numpy() for name in ('counts', 'baseline', 'scale', 'events', 'targets')}
    arrays['bin_counts'] = arrays['counts'].reshape(len(trials), len(units), 35, 5).sum(-1)
    hidden = record.get('diagnostic_mask')
    if hidden is None:
        hidden = response_masks(arrays['targets'].shape, original.masking.fraction,
                                original.masking.block_bins, original.seed + 10000)
    arrays['hidden'] = hidden.numpy()
    arrays['masks'] = [arrays['hidden']] + [response_masks(arrays['targets'].shape, original.masking.fraction,
        original.masking.block_bins, cfg.seed + 30000 + i).numpy() for i in range(cfg.training_masks - 1)]
    train = np.flatnonzero(trials.split.eq('train'))
    held = np.flatnonzero(trials.split.eq('validation'))
    error = masked_errors(reconstruction[held], arrays['targets'][held], arrays['hidden'][held])
    np.testing.assert_allclose(error.mean(), checkpoint['history'][-1]['validation_diagnostic_mse'], rtol=2e-4)
    print(f'Matched neural checkpoint {checkpoint["epoch"]}: hidden-bin MSE {error.mean():.6f}; '
          f'{len(train)} train / {len(held)} validation trials, {len(units)} neurons.', flush=True)
    return dict(arrays, trials=trials, units=units, train=train, held=held, reconstruction=reconstruction)


def masked_errors(prediction, target, hidden):
    return (((prediction - target).astype(np.float64) ** 2 * hidden).sum((0, 2)) / hidden.sum((0, 2)))


def inputs(data, base, basis, train, evaluate, scores, mode, rank, cfg):
    repeats = cfg.training_masks
    if mode == 'behavior':
        fitting, scoring = np.tile(base[train], (repeats, 1, 1)), base[evaluate]
    else:
        fitting = population_design(base, basis, train, scores[0], rank, repeats)
        scoring = population_design(base, basis, evaluate, scores[1], rank)
    baseline = np.tile(data['baseline'][train], (repeats, 1))
    counts = np.tile(data['bin_counts'][train], (repeats, 1, 1))
    mask = np.concatenate([m[train] for m in data['masks']])
    return fitting, baseline, basis, counts, mask, scoring, data['baseline'][evaluate]


def select_and_fit(data, signals, cfg, output):
    train, held = data['train'], data['held']
    segments = data['trials'].time_segment.to_numpy()
    # All inner validation blocks come from the 444 original training trials.
    folds = segments % cfg.inner_folds
    splits = [(train[folds[train] != f], train[folds[train] == f]) for f in range(cfg.inner_folds)]
    split_frame = data['trials'][['stored_trial_index', 'split', 'time_segment']].copy()
    split_frame['inner_fold'] = np.where(split_frame.split.eq('train'), folds, -1)
    split_frame.to_csv(output / 'selection_splits.csv', index=False)
    designs = {(mode, count): base_features(data, signals, count, cfg, mode == 'behavior')
               for mode, count in itertools.product(('behavior', 'population'), cfg.basis_counts)}
    selections = []
    tuning = pd.read_csv(output / 'inner_cv_metrics.csv').to_dict('records') if (output / 'inner_cv_metrics.csv').exists() else []
    for fold, (fitting, scoring) in enumerate(splits):
        if np.intersect1d(fitting, held).size or np.intersect1d(scoring, held).size:
            raise AssertionError('Outer validation trials entered GLM selection')
        print(f'Inner fold {fold + 1}/{cfg.inner_folds}: {len(fitting)} fit / {len(scoring)} score trials', flush=True)
        scores = population_scores(data, fitting, scoring, cfg)
        for mode, count in designs:
            base, basis = designs[(mode, count)]
            for rank in ([0] if mode == 'behavior' else cfg.population_dimensions):
                values = inputs(data, base, basis, fitting, scoring, scores, mode, rank, cfg)
                for ridge in cfg.ridge_strengths:
                    if any(r['mode'] == mode and r['basis_count'] == count and r['population_dimensions'] == rank
                           and r['ridge'] == ridge and r['fold'] == fold for r in tuning):
                        continue
                    start = time.monotonic()
                    rate, _, info = fit_predict(*values, ridge, cfg)
                    prediction = (rate - data['baseline'][scoring, :, None]) / data['scale'][None, :, None]
                    mse = masked_errors(prediction, data['targets'][scoring], data['hidden'][scoring]).mean()
                    row = dict(mode=mode, basis_count=count, population_dimensions=rank, ridge=ridge,
                        fold=fold, normalized_mse=mse, elapsed_s=time.monotonic() - start, **info)
                    tuning.append(row)
                    pd.DataFrame(tuning).to_csv(output / 'inner_cv_metrics.csv', index=False)
                    print(f'  {mode}: bases={count}, PCs={rank}, ridge={ridge:g}, MSE={mse:.4f}, '
                          f'gradient={info["gradient"]:.2g}, {row["elapsed_s"]:.1f}s', flush=True)
    frame = pd.DataFrame(tuning)
    grouped = frame.groupby(['mode', 'basis_count', 'population_dimensions', 'ridge']).normalized_mse.mean().reset_index()
    grouped.to_csv(output / 'inner_cv_summary.csv', index=False)
    population = population_scores(data, train, held, cfg)
    np.savez_compressed(output / 'cache/population_projection.npz', components=population[2].components_,
        mean=population[2].mean_, explained_variance=population[2].explained_variance_,
        explained_variance_ratio=population[2].explained_variance_ratio_)
    predictions = {}
    for mode in ('behavior', 'population'):
        selected = grouped[grouped['mode'] == mode].sort_values('normalized_mse').iloc[0]
        count, rank, ridge = int(selected.basis_count), int(selected.population_dimensions), float(selected.ridge)
        print(f'Final {mode}: bases={count}, PCs={rank}, ridge={ridge:g}', flush=True)
        base, basis = designs[(mode, count)]
        values = inputs(data, base, basis, train, held, population, mode, rank, cfg)
        rate, fitted, info = fit_predict(*values, ridge, cfg, polish=True)
        if not info['converged']:
            raise ValueError(f'Final {mode} GLM did not converge: {info}')
        np.savez_compressed(output / 'cache' / f'{mode}_coefficients.npz', **fitted)
        predictions[mode] = (rate - data['baseline'][held, :, None]) / data['scale'][None, :, None]
        selections.append(dict(mode=mode, basis_count=count, population_dimensions=rank,
                               ridge=ridge, inner_cv_mse=float(selected.normalized_mse), **info))
    pd.DataFrame(selections).to_csv(output / 'selected_models.csv', index=False)
    return predictions


def evaluate(data, predictions, cfg, output):
    held, train = data['held'], data['train']
    trials = data['trials'].iloc[held].reset_index(drop=True)
    units = data['units'].copy()
    target, mask = data['targets'][held], data['hidden'][held]
    predictions['reconstruction'] = data['reconstruction'][held]
    predictions['neuron_mean'] = np.broadcast_to(data['targets'][train].mean(0), target.shape).copy()
    conditions = data['trials'].condition.to_numpy()
    means = {c: data['targets'][train[conditions[train] == c]].mean(0) for c in np.unique(conditions)}
    predictions['condition_mean'] = np.stack([means[c] for c in conditions[held]])
    predictions['baseline_only'] = np.zeros_like(target)
    total = data['bin_counts'][train].sum(-1)
    concentrated = np.sort(total, axis=0)[-int(np.ceil(len(train) * .1)):].sum(0)
    fraction = concentrated / np.maximum(total.sum(0), 1)
    infrequent = fraction >= np.quantile(fraction, .75)
    mean_rate = total.mean(0) / 3.5
    sparse = mean_rate <= np.quantile(mean_rate, .25)
    units['infrequent_response_group'] = infrequent
    units['low_rate_group'] = sparse
    units['training_mean_rate_hz'] = mean_rate
    units.to_csv(output / 'units.csv', index=False)
    trials.to_csv(output / 'validation_trials.csv', index=False)
    np.savez_compressed(output / 'cache/validation_predictions.npz', observed=target, mask=mask,
        bin_counts=data['bin_counts'][held], baseline=data['baseline'][held], scale=data['scale'], **predictions)
    denom = ((target - predictions['condition_mean']) ** 2 * mask).sum((0, 2))
    neuron_denom = ((target - predictions['neuron_mean']) ** 2 * mask).sum((0, 2))
    unit_rows, trial_rows, sums, deviance_sums = [], [], {}, {}
    segments = trials.time_segment.to_numpy()
    blocks = np.unique(segments)
    counts_by_block = np.stack([mask[segments == b].sum((0, 2)) for b in blocks])
    for name, prediction in predictions.items():
        squared = (target.astype(float) - prediction.astype(float)) ** 2 * mask
        sums[name] = np.stack([squared[segments == b].sum((0, 2)) for b in blocks])
        raw_rate = data['baseline'][held, :, None] + prediction * data['scale'][None, :, None]
        clipped = np.maximum(raw_rate, .001) * .1
        y = data['bin_counts'][held]
        log_ratio = np.zeros_like(y)
        positive = y > 0
        log_ratio[positive] = y[positive] * np.log(y[positive] / clipped[positive])
        deviance = 2 * (log_ratio - y + clipped) * mask
        deviance_sums[name] = deviance.sum((0, 2)) / mask.sum((0, 2))
        error = squared.sum((0, 2))
        for n, unit in enumerate(units.itertuples()):
            unit_rows.append(dict(model=name, unit_id=unit.id, normalized_mse=error[n] / mask[:, n].sum(),
                within_condition_r2=1 - error[n] / denom[n] if denom[n] > 1e-10 else np.nan,
                trial_variation_r2=1 - error[n] / neuron_denom[n] if neuron_denom[n] > 1e-10 else np.nan,
                poisson_deviance=deviance_sums[name][n], negative_rate_fraction=float((raw_rate[:, n][mask[:, n]] < 0).mean()),
                infrequent=bool(infrequent[n]), low_rate=bool(sparse[n])))
        for t, trial in enumerate(trials.itertuples()):
            trial_rows.append(dict(model=name, stored_trial_index=trial.stored_trial_index,
                time_segment=trial.time_segment, condition=trial.condition,
                normalized_mse=(squared[t].sum(-1) / mask[t].sum(-1)).mean()))
    pd.DataFrame(unit_rows).to_csv(output / 'unit_metrics.csv', index=False)
    pd.DataFrame(trial_rows).to_csv(output / 'trial_metrics.csv', index=False)
    rng = np.random.default_rng(cfg.seed + 50000)
    samples = rng.integers(len(blocks), size=(cfg.bootstrap_repeats, len(blocks)))
    groups = dict(all=np.ones(len(units), bool), infrequent=infrequent, low_rate=sparse)
    rows = []
    neural_boot = (sums['reconstruction'][samples].sum(1) / counts_by_block[samples].sum(1))
    condition_sums = sums['condition_mean'].sum(0)
    for name in predictions:
        mse_per_unit = sums[name].sum(0) / counts_by_block.sum(0)
        boot_per_unit = sums[name][samples].sum(1) / counts_by_block[samples].sum(1)
        condition_r2 = 1 - np.divide(sums[name].sum(0), condition_sums,
            out=np.full(len(units), np.nan), where=condition_sums > 1e-10)
        trial_r2 = 1 - np.divide(sums[name].sum(0), neuron_denom,
            out=np.full(len(units), np.nan), where=neuron_denom > 1e-10)
        for group, selected in groups.items():
            boot = boot_per_unit[:, selected].mean(1)
            delta = (boot_per_unit[:, selected] - neural_boot[:, selected]).mean(1)
            low, high = np.quantile(boot, [.025, .975])
            dl, dh = np.quantile(delta, [.025, .975])
            rows.append(dict(model=name, group=group, neurons=int(selected.sum()),
                normalized_mse=mse_per_unit[selected].mean(), ci_low=low, ci_high=high,
                mse_minus_reconstruction=(mse_per_unit[selected] - sums['reconstruction'].sum(0)[selected] /
                                          counts_by_block.sum(0)[selected]).mean(),
                difference_ci_low=dl, difference_ci_high=dh,
                median_within_condition_r2=np.nanmedian(condition_r2[selected]),
                median_trial_variation_r2=np.nanmedian(trial_r2[selected]),
                mean_poisson_deviance=deviance_sums[name][selected].mean()))
    pd.DataFrame(rows).to_csv(output / 'summary.csv', index=False)
    print(pd.DataFrame(rows).query('group == "all"')[['model', 'normalized_mse', 'median_within_condition_r2']].to_string(index=False), flush=True)


def run(cfg):
    output = Path(cfg.output)
    if output.exists() and ((output / 'summary.csv').exists() or
                           OmegaConf.load(output / 'config.yaml') != cfg):
        raise FileExistsError(f'Completed or differently configured benchmark exists: {output}')
    (output / 'cache').mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = prepare(cfg)
    signals = behavioral_signals(data, cfg)
    predictions = select_and_fit(data, signals, cfg, output)
    evaluate(data, predictions, cfg, output)
    from src.experiments.reconstruction.glm_benchmark_plots import plot_results
    plot_results(cfg)
    print(f'Finished GLM comparison: {output}', flush=True)
