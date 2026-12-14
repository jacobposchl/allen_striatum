"""Independent response-family discovery, temporal resampling, and held-out checks."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from src.common.checkpoints import load_checkpoint
from src.models.learned_neuron_trial_reconstruction import LearnedNeuronTrialReconstruction
from src.experiments.reconstruction.pooled_data import load_cached, response_masks
from src.experiments.reconstruction.response_template_transfer import nearest_templates
from src.experiments.reconstruction.response_family_decoding import fitted_model, score


def curve_agreement(first, second):
    a, b = first - first.mean(), second - second.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    correlation = float(a @ b / norm) if norm > 1e-10 else np.nan
    rmse = float(np.sqrt(np.mean((first - second) ** 2)))
    relative = rmse / max(float(np.sqrt(np.mean(first ** 2))), .05)
    return correlation, rmse, relative


def match_centers(reference, centers):
    """Match full response vectors; correlation is reported separately from amplitude."""
    rows, columns = linear_sum_assignment(cdist(reference, centers, metric='sqeuclidean'))
    return rows, columns


@torch.inference_mode()
def load_best(source, cfg, cache):
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    train_cfg = OmegaConf.create(checkpoint['config'])
    record = load_cached(train_cfg, source)[checkpoint['recording']]
    trials, units = record['trials'], record['units']
    if checkpoint['unit_ids'] != units.id.astype(int).tolist() or checkpoint['trial_split'] != trials.split.tolist():
        raise ValueError('Best checkpoint does not match trial/unit metadata')
    keep = trials.split.isin(['train', 'validation']).to_numpy()
    if not keep.all():
        raise ValueError('This export requires recorded embeddings for all rows; handle purged rows explicitly')
    states = np.empty((len(trials), train_cfg.model.state_dim), np.float32)
    identity = None
    for folder, split in [('training', 'train'), ('validation', 'validation')]:
        selected = trials.split.eq(split).to_numpy()
        file = source / folder / 'epochs' / f'epoch_{checkpoint["epoch"]:02d}' / f'{checkpoint["recording"]}_embeddings.npz'
        with np.load(file) as data:
            states[selected] = data['trial_latents']
            if identity is None:
                identity = data['static_embeddings'].copy()
            else:
                np.testing.assert_array_equal(identity, data['static_embeddings'])
    model = LearnedNeuronTrialReconstruction(len(units), train_cfg.backbone,
        **OmegaConf.to_container(train_cfg.model)).to(cfg.device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    if train_cfg.get('initialization') is not None:
        original = load_checkpoint(Path(train_cfg.initialization.checkpoint))
        for name, value in checkpoint['model'].items():
            if name != 'neuron_codes.weight' and not torch.equal(value.cpu(), original['model'][name].cpu()):
                raise AssertionError(f'Frozen shared parameter changed: {name}')
        print('Verified every shared parameter is unchanged in the adapted model.', flush=True)
    codes = torch.from_numpy(identity).to(cfg.device)
    target = record['targets'].numpy()
    prediction = np.empty_like(target)
    # Decode the saved best-epoch latents, never the final-epoch reconstruction cache.
    for start in range(0, len(trials), train_cfg.evaluation_batch_size):
        stop = start + train_cfg.evaluation_batch_size
        with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
            values = model.predict(codes, torch.from_numpy(states[start:stop]).to(cfg.device))
        prediction[start:stop] = values.float().cpu().numpy()
    masks = response_masks(target.shape, train_cfg.masking.fraction, train_cfg.masking.block_bins, train_cfg.seed + 10000).numpy()
    train, held = trials.split.eq('train').to_numpy(), trials.split.eq('validation').to_numpy()
    loss = (((prediction[held] - target[held]) ** 2 * masks[held]).sum((0, 2)) /
            masks[held].sum((0, 2))).mean()
    expected = checkpoint['history'][-1]['validation_diagnostic_mse']
    np.testing.assert_allclose(loss, expected, rtol=2e-4, atol=2e-5)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache / 'best_outputs.npz', predictions=prediction, trial_latents=states, masks=masks,
                        trial_ids=trials.stored_trial_index, unit_ids=units.id)
    return dict(trials=trials, units=units, states=states, prediction=prediction, target=target, mask=masks,
                train=train, held=held, epoch=checkpoint['epoch'], config=train_cfg)


def context_curves(data, indices, count, seed, n_init=50):
    model = KMeans(n_clusters=count, n_init=n_init, random_state=seed).fit(data['states'][indices])
    assignments = model.predict(data['states'])
    minutes = data['trials'].onset_s.to_numpy() / 60
    order = np.argsort([np.median(minutes[indices[assignments[indices] == k]]) for k in range(count)])
    labels = np.argsort(order)[assignments]
    curves = np.stack([data['prediction'][indices[labels[indices] == k]].mean(0) for k in range(count)])
    if not np.isfinite(curves).all():
        raise ValueError('A resampled trial context has no observations')
    return labels, curves.reshape(-1, curves.shape[-1])


def fit_families(curves, count, seed, n_init=50):
    model = KMeans(n_clusters=count, n_init=n_init, random_state=seed).fit(curves)
    order = np.argsort(model.cluster_centers_.mean(1))
    return model.cluster_centers_[order]


def decode_families(data, templates, alpha, representation):
    values = data['target'] if representation == 'Raw responses' else data['prediction']
    labels = nearest_templates(values, templates)[0]
    features = np.eye(len(templates))[labels].reshape(len(labels), -1)
    right = data['trials'].animal_response.to_numpy()
    reward = data['trials'].rewarded.to_numpy()
    results = []
    for name, y in [('choice', right), ('outcome', reward), ('condition', 2 * right + reward)]:
        model = fitted_model(features, y, np.flatnonzero(data['train']), alpha, False)
        prediction = model.predict(features[data['held']])
        for trial, actual, predicted in zip(data['trials'].loc[data['held'], 'stored_trial_index'], y[data['held']], prediction):
            results.append(dict(target=name, trial_id=trial, observed=actual, predicted=predicted))
    return results


def template_errors(data, templates):
    y, mask = data['target'][data['held']], data['mask'][data['held']]
    labels = nearest_templates(y, templates, ~mask)[0]
    prediction = templates[labels]
    errors = ((prediction - y) ** 2 * mask).sum((1, 2)) / mask.sum((1, 2))
    observed = []
    for k, template in enumerate(templates):
        weight = mask & (labels == k)[..., None]
        count = weight.sum((0, 1))
        curve = np.divide((y * weight).sum((0, 1)), count, out=np.full(y.shape[-1], np.nan), where=count > 0)
        observed.append(curve)
    return errors, np.array(observed)


def uncertainty(tables, trials, cfg):
    """Paired recording-time-block intervals, conditional on the fitted models."""
    held = trials[trials.split.eq('validation')]
    ids = held.stored_trial_index.to_numpy()
    segments = held.time_segment.to_numpy()
    blocks = [np.flatnonzero(segments == s) for s in np.unique(segments)]
    rng = np.random.default_rng(cfg.seed + 800)
    draws = [np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
             for _ in range(cfg.bootstrap_score_repeats)]
    rows = []
    keys = ['run', 'dictionary', 'families', 'representation', 'target']
    predictions = tables['task_predictions']
    for values, group in predictions.groupby(keys):
        group = group.set_index('trial_id').loc[ids]
        y, p = group.observed.to_numpy(), group.predicted.to_numpy()
        source = predictions[(predictions.run == values[0]) & (predictions.dictionary == 'December 10') &
                             (predictions.representation == values[3]) & (predictions.target == values[4])]
        baseline = source.set_index('trial_id').loc[ids, 'predicted'].to_numpy()
        estimates, differences = [], []
        for draw in draws:
            # Samples missing a task class do not estimate the same balanced-accuracy target.
            if len(np.unique(y[draw])) != len(np.unique(y)):
                continue
            value = score(y[draw], p[draw], False)
            estimates.append(value)
            differences.append(value - score(y[draw], baseline[draw], False))
        lo, hi = np.quantile(estimates, [.025, .975])
        dlo, dhi = np.quantile(differences, [.025, .975])
        rows.append(dict(zip(keys, values), low=lo, high=hi, gain_low=dlo, gain_high=dhi,
                         gain=score(y, p, False) - score(y, baseline, False)))
    return pd.DataFrame(rows)


def run(cfg):
    torch.set_num_threads(cfg.cpu_threads)
    torch.set_float32_matmul_precision('high')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    reference = pd.read_csv(Path(cfg.reference) / 'conditional_response_groups/response_templates.csv')
    reference_centers = reference.iloc[:, 1:].to_numpy(np.float32).T
    times = reference.iloc[:, 0].to_numpy()
    reconstruction_rows, score_rows, task_predictions, stability_rows, matches, curve_rows, error_rows = [], [], [], [], [], [], []
    data_by_run, centers_by_run, observed_by_run = {}, {}, {}
    for run_name, path in cfg.runs.items():
        print(f'Analyzing {run_name}: {path}', flush=True)
        data = load_best(Path(path), cfg, output / 'cache' / run_name)
        data_by_run[run_name] = data
        trials, train, held = data['trials'], data['train'], data['held']
        if len(data_by_run) > 1:
            first = next(iter(data_by_run.values()))
            np.testing.assert_array_equal(first['trials'].stored_trial_index, trials.stored_trial_index)
            np.testing.assert_array_equal(first['train'], train)
            np.testing.assert_array_equal(first['mask'], data['mask'])
            np.testing.assert_array_equal(first['target'], data['target'])
        mask, y = data['mask'][held], data['target'][held]
        baseline = data['target'][train].mean(0)
        baseline_errors = ((y - baseline) ** 2 * mask).sum((1, 2)) / mask.sum((1, 2))
        for name, predicted in [('Full model', data['prediction'][held]), ('Training neuron mean', baseline)]:
            errors = ((y - predicted) ** 2 * mask).sum((1, 2)) / mask.sum((1, 2))
            reconstruction_rows.append(dict(run=run_name, predictor=name, best_epoch=data['epoch'],
                training_trials=int(train.sum()), validation_trials=int(held.sum()), mse=errors.mean(),
                improvement_percent=100 * (1 - errors.mean() / baseline_errors.mean())))
        indices = np.flatnonzero(train)
        contexts, curves = context_curves(data, indices, cfg.trial_groups, cfg.seed)
        trials.assign(context=contexts + 1).to_csv(output / f'{run_name}_trial_contexts.csv', index=False)
        centers_by_run[run_name] = {}
        for count in cfg.response_counts:
            centers = fit_families(curves, count, cfg.seed)
            centers_by_run[run_name][count] = centers
            errors, observed = template_errors(data, centers)
            if count == 6:
                observed_by_run[run_name] = observed
            for k, center in enumerate(centers):
                for t, value, obs in zip(times, center, observed[k]):
                    curve_rows.append(dict(run=run_name, families=count, family=k + 1, time_s=t,
                                           template=value, observed_hidden=obs))
            for trial, err in zip(trials.loc[held, 'stored_trial_index'], errors):
                error_rows.append(dict(run=run_name, dictionary='New families', families=count, trial_id=trial, error=err))
            score_rows.append(dict(run=run_name, dictionary='New families', families=count, hidden_mse=errors.mean(),
                improvement_percent=100 * (1 - errors.mean() / baseline_errors.mean())))
            for representation in ['Raw responses', 'Model predictions']:
                for row in decode_families(data, centers, cfg.ridge_alpha, representation):
                    task_predictions.append(dict(run=run_name, dictionary='New families', families=count,
                                                  representation=representation, **row))
        for representation in ['Raw responses', 'Model predictions']:
            for row in decode_families(data, reference_centers, cfg.ridge_alpha, representation):
                task_predictions.append(dict(run=run_name, dictionary='December 10', families=6,
                                              representation=representation, **row))
        errors, _ = template_errors(data, reference_centers)
        score_rows.append(dict(run=run_name, dictionary='December 10', families=6, hidden_mse=errors.mean(),
                               improvement_percent=100 * (1 - errors.mean() / baseline_errors.mean())))
        for trial, err in zip(trials.loc[held, 'stored_trial_index'], errors):
            error_rows.append(dict(run=run_name, dictionary='December 10', families=6, trial_id=trial, error=err))
        new_centers = centers_by_run[run_name][6]
        reference_rows, new_rows = match_centers(reference_centers, new_centers)
        for first, second in zip(reference_rows, new_rows):
            corr, rmse, relative = curve_agreement(reference_centers[first], new_centers[second])
            obs_corr = curve_agreement(new_centers[second], observed_by_run[run_name][second])[0]
            matches.append(dict(run=run_name, reference_family=first + 1, new_family=second + 1,
                                shape_correlation=corr, rmse=rmse, relative_rmse=relative,
                                hidden_observed_correlation=obs_corr))
        rng = np.random.default_rng(cfg.seed)
        blocks = [np.flatnonzero(train & trials.time_segment.eq(s).to_numpy()) for s in sorted(trials.time_segment.unique())]
        for repeat in range(cfg.bootstrap_repeats):
            sampled = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
            seed = cfg.seed + repeat + 1
            alternate_context, alternate_curves = context_curves(data, sampled, cfg.trial_groups, seed, n_init=10)
            context_ari = adjusted_rand_score(contexts[train], alternate_context[train])
            for count in cfg.response_counts:
                base = centers_by_run[run_name][count]
                alternate = fit_families(alternate_curves, count, seed, n_init=10)
                first, second = match_centers(base, alternate)
                occupancy = np.bincount(nearest_templates(alternate_curves, alternate)[0], minlength=count) / len(alternate_curves)
                for a, b in zip(first, second):
                    corr, rmse, relative = curve_agreement(base[a], alternate[b])
                    stability_rows.append(dict(run=run_name, families=count, repeat=repeat, family=a + 1,
                        shape_correlation=corr, rmse=rmse, relative_rmse=relative, context_ari=context_ari,
                        context_neuron_fraction=occupancy[b]))
            if (repeat + 1) % 10 == 0:
                print(f'{run_name}: resampled both clustering stages for {repeat + 1}/{cfg.bootstrap_repeats} time-block draws.', flush=True)
    predictions = pd.DataFrame(task_predictions)
    decoding = []
    for keys, rows in predictions.groupby(['run', 'dictionary', 'families', 'representation', 'target']):
        decoding.append(dict(zip(['run', 'dictionary', 'families', 'representation', 'target'], keys),
                             balanced_accuracy=score(rows.observed, rows.predicted, False), trials=len(rows)))
    tables = {'reconstruction': pd.DataFrame(reconstruction_rows), 'template_scores': pd.DataFrame(score_rows),
        'task_decoding': pd.DataFrame(decoding), 'task_predictions': predictions, 'bootstrap_stability': pd.DataFrame(stability_rows),
        'matched_templates': pd.DataFrame(matches), 'response_templates': pd.DataFrame(curve_rows), 'template_trial_errors': pd.DataFrame(error_rows)}
    similarities = []
    for name in cfg.runs:
        for i, source_curve in enumerate(reference_centers, 1):
            for j, target_curve in enumerate(centers_by_run[name][6], 1):
                corr, rmse, relative = curve_agreement(source_curve, target_curve)
                similarities.append(dict(run=name, reference_family=i, new_family=j,
                                         shape_correlation=corr, rmse=rmse, relative_rmse=relative))
    tables['all_template_similarities'] = pd.DataFrame(similarities)
    tables['task_uncertainty'] = uncertainty(tables, next(iter(data_by_run.values()))['trials'], cfg)
    for name, table in tables.items():
        table.to_csv(output / f'{name}.csv', index=False)
    from src.experiments.reconstruction.family_reproducibility_plots import plot
    plot(cfg, tables, reference_centers, times)
    print(tables['reconstruction'].round(4).to_string(index=False), flush=True)
    print(tables['matched_templates'].round(3).to_string(index=False), flush=True)
    print(tables['task_decoding'].query('families == 6').round(3).to_string(index=False), flush=True)
    print(f'Completed: {output}', flush=True)
