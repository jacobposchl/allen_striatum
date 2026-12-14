"""Probe response magnitude, temporal shape, and spike-time centroids in frozen latents."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.experiments.reconstruction.data import sha256
from src.experiments.reconstruction.latent_readouts import FrozenReadout, folds, score_predictions


def response_targets(counts, bin_size_s, analysis_bin_s):
    factor = round(analysis_bin_s / bin_size_s)
    if factor < 1 or counts.shape[-1] % factor or not np.isclose(factor * bin_size_s, analysis_bin_s):
        raise ValueError('Analysis bins must divide the window and match integer input bins')
    rates = counts.astype(float).reshape(*counts.shape[:2], -1, factor).sum(-1) / analysis_bin_s
    average = rates.mean(-1, keepdims=True)
    return np.concatenate([average, rates - average], axis=-1)


def remove_template_gain(values, template):
    denominator = (template ** 2).sum(-1, keepdims=True)
    coefficient = np.divide((values * template).sum(-1, keepdims=True), denominator,
                            out=np.zeros_like(values[..., :1]), where=denominator > 1e-10)
    return values - coefficient * template


def metric_rows(y, prediction, baseline, outer, evaluation, metadata, method):
    groups = [(0, 1), (1, y.shape[-1])]
    scores = score_predictions(y, prediction, baseline, groups)
    actual_timing, predicted_timing = np.zeros_like(y[..., 1:]), np.zeros_like(y[..., 1:])
    splits = [(np.arange(len(y)), np.arange(len(y)))] if evaluation == 'fitted' else outer
    for train, test in splits:
        template = y[train, :, 1:].mean(0)
        actual_timing[test] = remove_template_gain(y[test, :, 1:], template)
        predicted_timing[test] = remove_template_gain(prediction[test, :, 1:], template)
    timing = score_predictions(actual_timing, predicted_timing, np.zeros_like(actual_timing), [(0, actual_timing.shape[-1])])[:, 0]
    rows = metadata.copy()
    rows['method'], rows['evaluation'] = method, evaluation
    rows['rate_r2'], rows['shape_r2'], rows['gain_removed_shape_r2'] = scores[:, 0], scores[:, 1], timing
    return rows


def summarize(table, cfg):
    rows = []
    for (key, method, evaluation), frame in table.groupby(['recording_id', 'method', 'evaluation'], sort=False):
        active = frame.loc[frame.observed_mean_hz >= cfg.active_rate_hz]
        row = dict(recording_id=key, session=key[7:17], method=method, evaluation=evaluation, units=len(active))
        for metric in ['rate_r2', 'shape_r2', 'gain_removed_shape_r2']:
            row[metric + '_median'] = active[metric].median()
            row[metric + '_positive_fraction'] = active[metric].gt(0).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def centroid_probes(counts, z, local, trial_time, cfg, metadata, key, decoder_counts):
    """Mean spike time is invariant to uniformly scaling a trial's spike counts."""
    total = counts.sum(-1)
    bin_centers = (np.arange(counts.shape[-1]) + .5) * cfg.source_bin_s - cfg.source_seconds_each_side
    centroid = np.divide(counts @ bin_centers, total, out=np.full_like(total, np.nan, dtype=float), where=total > 0)
    decoder_centroid = (decoder_counts @ bin_centers) / decoder_counts.sum(-1)
    population_rate = total.mean(1) / (2 * cfg.source_seconds_each_side)
    rows, examples = [], []
    eligible = (total >= cfg.centroid.min_spikes).sum(0) >= cfg.centroid.min_trials
    for number, unit in enumerate(np.flatnonzero(eligible), 1):
        valid = total[:, unit] >= cfg.centroid.min_spikes
        y = centroid[valid, unit, None, None]
        controls = np.column_stack([total[valid, unit], population_rate[valid], trial_time[valid]])
        inputs = dict(population_whitened_linear=(z[valid], 'linear', True),
                      population_rbf=(z[valid], 'rbf', False),
                      rate_time_linear=(controls, 'linear', True),
                      rate_time_rbf=(controls, 'rbf', False),
                      population_and_controls_linear=(np.column_stack([z[valid], controls]), 'linear', True),
                      local_linear=(local[valid, unit], 'linear', False),
                      existing_decoder=(None, None, None))
        outer = folds(len(y), cfg.outer_folds, cfg.seed)
        for method, (features, kind, whiten) in inputs.items():
            if method == 'existing_decoder':
                old = decoder_centroid[valid, unit, None, None]
                result = dict(fitted=old - old.mean(0) + y.mean(0), oof=np.empty_like(y), baseline=np.empty_like(y))
                for train, test in outer:
                    result['oof'][test] = old[test] - old[train].mean(0) + y[train].mean(0)
                    result['baseline'][test] = y[train].mean(0)
            else:
                readout = FrozenReadout(features, kind, whiten, cfg, [(0, 1)], outer)
                result = readout.predict(y)
                del readout
            for evaluation, prediction in [('fitted', result['fitted']), ('readout_oof', result['oof'])]:
                baseline = y.mean(0, keepdims=True) if evaluation == 'fitted' else result['baseline']
                score = score_predictions(y, prediction, baseline, [(0, 1)])[0, 0]
                rows.append(dict(recording_id=key, unit_id=int(metadata.unit_id.iloc[unit]), unit_row=unit,
                                 method=method, evaluation=evaluation, trials=int(valid.sum()), centroid_r2=score,
                                 centroid_sd_ms=float(y.std() * 1000), observed_mean_hz=metadata.observed_mean_hz.iloc[unit],
                                 mae_ms=float(np.abs(y - prediction).mean() * 1000)))
            if method in ['population_whitened_linear', 'population_rbf', 'local_linear', 'rate_time_rbf', 'existing_decoder']:
                examples.append(pd.DataFrame(dict(recording_id=key, unit_id=int(metadata.unit_id.iloc[unit]),
                                                   trial_row=np.flatnonzero(valid), method=method,
                                                   observed_centroid_s=y[:, 0, 0],
                                                   fitted_centroid_s=result['fitted'][:, 0, 0],
                                                   readout_oof_centroid_s=result['oof'][:, 0, 0])))
        if number % 50 == 0:
            print(f'  Centroid readouts: {number}/{eligible.sum()} eligible neurons', flush=True)
    return pd.DataFrame(rows), pd.concat(examples, ignore_index=True) if examples else pd.DataFrame()


def run(cfg):
    if cfg.outer_folds < 2 or cfg.inner_folds < 2 or min(cfg.alphas) <= 0 or cfg.shuffle_repeats < 1:
        raise ValueError('Readout folds, positive ridge penalties, and shuffled controls are required')
    torch.set_num_threads(cfg.cpu_threads)
    torch.set_grad_enabled(False)
    source, local_source, output = Path(cfg.model_run), Path(cfg.local_run), Path(cfg.output)
    checkpoint_hash = sha256(source / 'checkpoint.pt')
    source_cfg = OmegaConf.load(source / 'config.yaml')
    cfg.source_bin_s = source_cfg.bin_size_s
    cfg.source_seconds_each_side = source_cfg.seconds_each_side
    base = Path(source_cfg.data_run)
    inventory = pd.read_csv(source / 'recordings.csv')
    trial_table = pd.read_csv(source / 'trials.csv')
    all_z = np.load(source / 'dynamic_latents.npy')
    if all_z.shape != (len(trial_table), source_cfg.model.state_dim):
        raise ValueError('Population latents and trial metadata disagree')
    expected_hashes = pd.read_csv(source / 'input_cache_hashes.csv').set_index('recording_id')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.update(checkpoint_sha256=checkpoint_hash,
                    interpretation='Frozen encoder fitted to all trials. Fitted and nested readout-OOF scores are descriptive information diagnostics, not held-out encoder generalization.',
                    targets=f'Mean rate; time-centered {cfg.analysis_bin_s:g}-s profile. Gain-removed evaluation additionally projects out the training-average time profile. Centroid uses raw spike counts on trials with at least {cfg.centroid.min_spikes} spikes.',
                    controls='Population mean rate; recording time; population temporal profile; prior activity-derived per-neuron 8D code. Shuffles permute whole trial response targets jointly across units, using either rerun nested selection or the true-alignment hyperparameters to match readout flexibility.',
                    whitening='Training-only SVD whitening; singular directions below whitening_rtol times the largest are discarded to exclude float32 numerical nulls.')
    OmegaConf.save(OmegaConf.create(resolved), output / 'config.yaml')
    all_rows, null_rows, selections, centroid_rows, centroid_predictions, split_rows = [], [], [], [], [], []
    started = time.monotonic()
    for entry in inventory.itertuples():
        key = entry.recording_id
        cache = base / 'cache' / f'{key}.npz'
        if sha256(cache) != expected_hashes.loc[key, 'cache_sha256']:
            raise ValueError(f'Prepared counts changed: {key}')
        with np.load(cache) as data:
            counts = data['counts']
        units = pd.read_csv(source / 'recordings' / key / 'units.csv')
        trials = pd.read_csv(source / 'recordings' / key / 'trials.csv')
        local_units = pd.read_csv(local_source / 'recordings' / key / 'units.csv')
        local_trials = pd.read_csv(local_source / 'recordings' / key / 'trials.csv')
        if units.source_unit_row.tolist() != local_units.source_unit_row.tolist() or trials.stored_trial_index.tolist() != local_trials.stored_trial_index.tolist():
            raise ValueError(f'Local-code positive control has different unit or trial ordering: {key}')
        rows = np.flatnonzero(trial_table.recording_id.eq(key))
        if trial_table.iloc[rows].stored_trial_index.tolist() != trials.stored_trial_index.tolist():
            raise ValueError(f'Global latent order differs from cached trials: {key}')
        if counts.shape != (len(trials), len(units), source_cfg.model.time_bins):
            raise ValueError(f'Count shape differs: {key}')
        z = all_z[rows]
        local = np.load(local_source / 'recordings' / key / 'local_latents.npy')
        if local.shape[:2] != counts.shape[:2] or not np.isfinite(z).all() or not np.isfinite(local).all():
            raise ValueError('Invalid input embeddings')
        y = response_targets(counts, cfg.source_bin_s, cfg.analysis_bin_s)
        groups = [(0, 1), (1, y.shape[-1])]
        active = y[..., 0].mean(0) >= cfg.active_rate_hz
        metadata = pd.DataFrame(dict(recording_id=key, unit_row=np.arange(len(units)), unit_id=units.id,
                                     region=units.ccf_acronym, sorting=units.decoder_label,
                                     observed_mean_hz=y[..., 0].mean(0)))
        outer = folds(len(y), cfg.outer_folds, cfg.seed)
        for fold, (_, test) in enumerate(outer):
            split_rows.append(pd.DataFrame(dict(recording_id=key, trial_row=test,
                                                stored_trial_index=trials.stored_trial_index.iloc[test].to_numpy(), readout_fold=fold)))
        print(f'{key[7:17]}: {len(y)} trials, {len(units)} neurons; {active.sum()} active units', flush=True)
        native_prediction = np.load(source / 'cache' / f'{key}_reconstructed_counts.npy')
        old = response_targets(native_prediction, cfg.source_bin_s, cfg.analysis_bin_s)
        old_fitted = old - old.mean(0) + y.mean(0)
        old_oof, baseline = np.empty_like(y), np.empty_like(y)
        for train, test in outer:
            old_oof[test] = old[test] - old[train].mean(0) + y[train].mean(0)
            baseline[test] = y[train].mean(0)
        for evaluation, prediction, reference in [('fitted', old_fitted, y.mean(0, keepdims=True)), ('readout_oof', old_oof, baseline)]:
            all_rows.append(metric_rows(y, prediction, reference, outer, evaluation, metadata, 'existing_decoder'))
        profile = y[:, :, 1:].mean(1) + y[:, :, :1].mean(1)
        time_s = trials.goCue_start_time.to_numpy()
        methods = dict(population_linear=(z, 'linear', False),
                       population_whitened_linear=(z, 'linear', True),
                       population_rbf=(z, 'rbf', False),
                       population_whitened_rbf=(z, 'rbf', True),
                       rate_only_rbf=(y[..., :1].mean(1), 'rbf', False),
                       recording_time_rbf=(time_s[:, None], 'rbf', False),
                       population_profile_linear=(profile, 'linear', False),
                       local_linear=(local, 'linear', False))
        saved = dict(targets=y.astype(np.float32), existing_decoder=old_fitted.astype(np.float32))
        for method, (features, kind, whiten) in methods.items():
            readout = FrozenReadout(features, kind, whiten, cfg, groups, outer)
            result = readout.predict(y)
            for evaluation, prediction, reference in [('fitted', result['fitted'], y.mean(0, keepdims=True)),
                                                       ('readout_oof', result['oof'], result['baseline'])]:
                all_rows.append(metric_rows(y, prediction, reference, outer, evaluation, metadata, method))
            scores = score_predictions(y, result['oof'], result['baseline'], groups)
            print(f'  {method}: readout-OOF median rate R2={np.nanmedian(scores[active, 0]):.4f}; shape R2={np.nanmedian(scores[active, 1]):.4f}', flush=True)
            for fold, chosen in enumerate([*result['selected'], result['full_selected']]):
                for unit in range(len(units)):
                    for group, name in enumerate(['rate', 'shape']):
                        alpha, length = result['parameters'][chosen[unit, group]]
                        selections.append(dict(recording_id=key, unit_id=int(units.id.iloc[unit]), method=method,
                                               fold=fold if fold < len(outer) else 'full', target=name, alpha=alpha, rbf_length=length))
            if method in ['population_whitened_linear', 'population_whitened_rbf', 'rate_only_rbf', 'local_linear']:
                saved[method + '_fitted'], saved[method + '_oof'] = result['fitted'], result['oof']
            if method in ['population_whitened_linear', 'population_whitened_rbf']:
                rng = np.random.default_rng(cfg.seed + 200)
                for repeat in range(cfg.shuffle_repeats):
                    shuffled_y = y[rng.permutation(len(y))]
                    for selection_name, selection in [('retuned', None), ('matched_flexibility', result)]:
                        null = readout.predict(shuffled_y, selection=selection)
                        for evaluation, prediction, reference in [('fitted', null['fitted'], shuffled_y.mean(0, keepdims=True)),
                                                                   ('readout_oof', null['oof'], null['baseline'])]:
                            table = metric_rows(shuffled_y, prediction, reference, outer, evaluation, metadata, method)
                            table['repeat'], table['null_selection'] = repeat, selection_name
                            null_rows.append(table)
                    if (repeat + 1) % 5 == 0:
                        print(f'    Shuffled trial alignments: {repeat + 1}/{cfg.shuffle_repeats}', flush=True)
            del readout
        np.savez_compressed(output / 'cache' / f'{key}_readouts.npz', **saved)
        centroids, predictions = centroid_probes(counts, z, local, time_s, cfg, metadata, key, native_prediction)
        centroid_rows.append(centroids)
        centroid_predictions.append(predictions)
        print(f'  Completed session diagnostics; elapsed {time.monotonic() - started:.0f}s', flush=True)
        pd.concat(all_rows, ignore_index=True).to_csv(output / 'unit_readouts.csv', index=False)
        pd.concat(null_rows, ignore_index=True).to_csv(output / 'shuffled_readouts.csv', index=False)
        pd.concat(centroid_rows, ignore_index=True).to_csv(output / 'centroid_readouts.csv', index=False)
        pd.concat(centroid_predictions, ignore_index=True).to_csv(output / 'centroid_predictions.csv', index=False)
    table = pd.concat(all_rows, ignore_index=True)
    summarize(table, cfg).to_csv(output / 'readout_summary.csv', index=False)
    pd.DataFrame(selections).to_csv(output / 'readout_hyperparameters.csv', index=False)
    pd.concat(split_rows, ignore_index=True).to_csv(output / 'readout_folds.csv', index=False)
    if sha256(source / 'checkpoint.pt') != checkpoint_hash:
        raise RuntimeError('Source neural checkpoint changed during the diagnostic')
    from src.experiments.reconstruction.latent_information_plots import plot
    plot(cfg, output)
    print(f'Frozen-latent diagnostic complete: {output}', flush=True)
