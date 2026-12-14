"""Compare six-way clustering with a fixed neural model and distributed holdout."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.pooled_data import load_cached, response_masks
from src.experiments.reconstruction.response_template_transfer import nearest_templates
from src.experiments.reconstruction.response_family_decoding import fitted_model, score
from src.experiments.reconstruction.family_reproducibility import context_curves, curve_agreement


METHODS = ('reference', 'reconstructed', 'joint', 'observed')


def fit(values, cfg, seed, bootstrap=False):
    return KMeans(n_clusters=cfg.clusters, random_state=seed, max_iter=cfg.kmeans_max_iter,
                  n_init=cfg.bootstrap_n_init if bootstrap else cfg.kmeans_n_init).fit(values)


def prepare(cfg):
    source = Path(cfg.source)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    training_cfg = OmegaConf.create(checkpoint['config'])
    record = load_cached(training_cfg, source)[checkpoint['recording']]
    trials, units = record['trials'], record['units']
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, reconstructed = decoder_features(checkpoint, identity, states, cfg)
    observed = record['targets'].numpy()
    hidden = response_masks(observed.shape, training_cfg.masking.fraction,
                            training_cfg.masking.block_bins, training_cfg.seed + 10000).numpy()
    train = np.flatnonzero(trials.split.eq('train'))
    held = np.flatnonzero(trials.split.eq('validation'))
    if len(train) + len(held) != len(trials):
        raise ValueError('Every trial must have exported train/validation embeddings')
    loss = (((reconstructed[held] - observed[held]) ** 2 * hidden[held]).sum((0, 2)) /
            hidden[held].sum((0, 2))).mean()
    expected = checkpoint['history'][-1]['validation_diagnostic_mse']
    np.testing.assert_allclose(loss, expected, rtol=2e-4, atol=2e-5)
    templates = pd.read_csv(source / 'conditional_response_groups/response_templates.csv').iloc[:, 1:].to_numpy(np.float32).T
    if templates.shape != (cfg.clusters, observed.shape[-1]):
        raise ValueError('Reference template count or response bins do not match')
    for values in (observed, reconstructed, joint):
        if not np.isfinite(values).all() or values.shape[:2] != observed.shape[:2]:
            raise ValueError('Invalid or mismatched neuron–trial observations')
    print(f'Checkpoint {checkpoint["epoch"]}; {len(train)} training / {len(held)} validation trials; '
          f'{len(units)} neurons. Reproduced validation MSE {loss:.5f}.', flush=True)
    return dict(trials=trials, units=units, train=train, held=held, states=states,
                reconstructed=reconstructed, observed=observed, joint=joint, hidden=hidden,
                reference=templates, prediction=reconstructed, config=training_cfg)


def discover(data, name, rows, cfg, seed, bootstrap=False):
    """All fitting uses the supplied training-trial rows, including bootstrap multiplicity."""
    if name == 'reference':
        if not bootstrap:
            centers = data['reference'].copy()
        else:
            _, curves = context_curves(data, rows, cfg.clusters, seed, cfg.bootstrap_n_init)
            centers = fit(curves, cfg, seed, True).cluster_centers_
        labels = nearest_templates(data['reconstructed'], centers)[0]
        return centers, labels, centers.copy()
    values = data[name]
    selected = values[rows].reshape(-1, values.shape[-1])
    model = fit(selected, cfg, seed, bootstrap)
    labels = model.predict(values.reshape(-1, values.shape[-1])).reshape(values.shape[:2])
    if name == 'joint':
        # Response-space means show what each hidden-space cluster predicts.
        curves = np.stack([data['reconstructed'][rows][labels[rows] == k].mean(0)
                           for k in range(cfg.clusters)])
    else:
        curves = model.cluster_centers_.copy()
    return model.cluster_centers_, labels, curves


def align_to_reference(centers, labels, curves, reference):
    _, order = linear_sum_assignment(cdist(reference, curves, metric='sqeuclidean'))
    return centers[order], np.argsort(order)[labels], curves[order]


def bootstrap_stability(data, fits, cfg, output):
    rng = np.random.default_rng(cfg.seed + 1000)
    segments = data['trials'].time_segment.to_numpy()
    blocks = np.unique(segments[data['train']])
    summary, details = [], []
    for repeat in range(cfg.block_bootstrap_repeats):
        sampled = rng.choice(blocks, len(blocks), replace=True)
        rows = np.concatenate([data['train'][segments[data['train']] == b] for b in sampled])
        for name in METHODS:
            centers, labels, curves = discover(data, name, rows, cfg, cfg.seed + repeat + 1, True)
            base = fits[name]['labels'][data['held']].ravel()
            other = labels[data['held']].ravel()
            contingency = np.bincount(base * cfg.clusters + other,
                                      minlength=cfg.clusters ** 2).reshape(cfg.clusters, cfg.clusters)
            a, b = linear_sum_assignment(-contingency)
            mapping = np.empty(cfg.clusters, int)
            mapping[b] = a
            aligned = mapping[other]
            summary.append(dict(repeat=repeat, method=name, heldout_ari=adjusted_rand_score(base, other),
                                occupied_training_blocks=len(np.unique(sampled))))
            for k, match in zip(a, b):
                intersection = np.sum((base == k) & (aligned == k))
                union = np.sum((base == k) | (aligned == k))
                correlation, rmse, _ = curve_agreement(fits[name]['curves'][k], curves[match])
                details.append(dict(repeat=repeat, method=name, cluster=k + 1,
                    assignment_jaccard=intersection / union if union else np.nan,
                    response_correlation=correlation, response_rmse=rmse))
        pd.DataFrame(summary).to_csv(output / 'bootstrap_stability.csv', index=False)
        pd.DataFrame(details).to_csv(output / 'bootstrap_cluster_stability.csv', index=False)
        print(f'Time-block clustering bootstrap {repeat + 1}/{cfg.block_bootstrap_repeats}', flush=True)


def evaluate(data, fits, cfg, output):
    trials, train, held = data['trials'], data['train'], data['held']
    observed, mask = data['observed'], data['hidden']
    # Raw all-bin assignments answer the descriptive clustering question. A separate
    # visible-bin control never uses the response bins scored for reconstruction.
    assignments = {name: result['labels'] for name, result in fits.items()}
    assignments['observed_visible'] = nearest_templates(observed, fits['observed']['centers'], ~mask)[0]
    labels_frame = pd.DataFrame(dict(stored_trial_index=np.repeat(trials.stored_trial_index, len(data['units'])),
        unit_id=np.tile(data['units'].id, len(trials)), split=np.repeat(trials.split, len(data['units']))))
    for name, labels in assignments.items():
        labels_frame[name] = labels.ravel() + 1
    labels_frame.to_csv(output / 'assignments.csv', index=False)
    curves, counts = [], []
    bin_time = np.arange(observed.shape[-1]) * data['config'].data.response_bin_s + \
        data['config'].data.response_start_s + data['config'].data.response_bin_s / 2
    for name, labels in assignments.items():
        for k in range(cfg.clusters):
            selected = labels[held] == k
            n = int(selected.sum())
            counts.append(dict(method=name, cluster=k + 1, train_pairs=int((labels[train] == k).sum()),
                               validation_pairs=n, validation_fraction=n / selected.size))
            for index, t in enumerate(bin_time):
                hidden_selected = selected & mask[held, :, index]
                curves.append(dict(method=name, cluster=k + 1, time_s=t,
                    mean_reconstructed=float(data['reconstructed'][held, :, index][selected].mean()) if n else np.nan,
                    mean_observed=float(observed[held, :, index][selected].mean()) if n else np.nan,
                    mean_hidden_observed=float(observed[held, :, index][hidden_selected].mean()) if hidden_selected.any() else np.nan,
                    hidden_count=int(hidden_selected.sum())))
    pd.DataFrame(curves).to_csv(output / 'validation_response_curves.csv', index=False)
    pd.DataFrame(counts).to_csv(output / 'cluster_counts.csv', index=False)
    agreement = []
    for first in METHODS:
        for second in METHODS:
            a, b = assignments[first][held].ravel(), assignments[second][held].ravel()
            agreement.append(dict(first=first, second=second, ari=adjusted_rand_score(a, b),
                                  nmi=normalized_mutual_info_score(a, b)))
    pd.DataFrame(agreement).to_csv(output / 'between_method_agreement.csv', index=False)

    # The statistical unit is a trial, with neurons equally weighted within trial.
    predictors = {name: fits[name]['curves'][assignments[name][held]]
                  for name in ('reference', 'reconstructed', 'joint')}
    predictors['observed_visible'] = fits['observed']['centers'][assignments['observed_visible'][held]]
    predictors['continuous_model'] = data['reconstructed'][held]
    predictors['training_neuron_mean'] = observed[train].mean(0)[None]
    predictors['zero_change'] = np.zeros_like(observed[held])
    losses = []
    for name, prediction in predictors.items():
        per_trial = (((prediction - observed[held]) ** 2 * mask[held]).sum(-1) / mask[held].sum(-1)).mean(1)
        for row, value in zip(held, per_trial):
            losses.append(dict(method=name, stored_trial_index=int(trials.iloc[row].stored_trial_index),
                               time_segment=int(trials.iloc[row].time_segment), hidden_mse=value))
    loss_frame = pd.DataFrame(losses)
    loss_frame.to_csv(output / 'hidden_bin_trial_errors.csv', index=False)

    targets = dict(choice=trials.animal_response.to_numpy(int), outcome=trials.rewarded.to_numpy(int))
    targets['condition'] = 2 * targets['choice'] + targets['outcome']
    predictions = []
    for name, labels in assignments.items():
        onehot = np.eye(cfg.clusters, dtype=np.float64)[labels]
        for representation, x in [('neurons', onehot.reshape(len(trials), -1)), ('frequencies', onehot.mean(1))]:
            for target, y in targets.items():
                model = fitted_model(x, y, train, cfg.decoder_alpha, False)
                predicted = model.predict(x[held])
                for row, pred in zip(held, predicted):
                    predictions.append(dict(method=name, features=representation, target=target,
                        stored_trial_index=int(trials.iloc[row].stored_trial_index),
                        time_segment=int(trials.iloc[row].time_segment), observed=int(y[row]), predicted=int(pred)))
        print(f'Completed held-out task readouts: {name}', flush=True)
    predictions = pd.DataFrame(predictions)
    predictions.to_csv(output / 'task_predictions.csv', index=False)
    summarize_uncertainty(predictions, loss_frame, cfg, output)


def summarize_uncertainty(predictions, losses, cfg, output):
    first = predictions[(predictions.method == 'reference') & (predictions.features == 'neurons') &
                        (predictions.target == 'choice')].sort_values('stored_trial_index')
    segments = first.time_segment.to_numpy()
    blocks = np.unique(segments)
    rng = np.random.default_rng(cfg.seed + 2000)
    samples = [np.concatenate([np.flatnonzero(segments == b) for b in rng.choice(blocks, len(blocks), replace=True)])
               for _ in range(cfg.confidence_repeats)]
    rows = []
    for (name, features, target), frame in predictions.groupby(['method', 'features', 'target'], sort=False):
        frame = frame.sort_values('stored_trial_index')
        reference = predictions[(predictions.method == 'reference') & (predictions.features == features) &
                                (predictions.target == target)].sort_values('stored_trial_index')
        np.testing.assert_array_equal(frame.stored_trial_index, first.stored_trial_index)
        y, pred, ref = frame.observed.to_numpy(), frame.predicted.to_numpy(), reference.predicted.to_numpy()
        boots = [(score(y[s], pred[s], False), score(y[s], pred[s], False) - score(y[s], ref[s], False))
                 for s in samples if len(np.unique(y[s])) == len(np.unique(y))]
        limits = np.quantile(boots, [.025, .975], axis=0)
        rows.append(dict(method=name, features=features, target=target, validation_trials=len(y),
            balanced_accuracy=score(y, pred, False), ci_low=limits[0, 0], ci_high=limits[1, 0],
            difference_from_reference=score(y, pred, False) - score(y, ref, False),
            difference_ci_low=limits[0, 1], difference_ci_high=limits[1, 1]))
    pd.DataFrame(rows).to_csv(output / 'task_metrics.csv', index=False)
    rows = []
    reference = losses[losses.method == 'reference'].sort_values('stored_trial_index').hidden_mse.to_numpy()
    for name, frame in losses.groupby('method', sort=False):
        frame = frame.sort_values('stored_trial_index')
        np.testing.assert_array_equal(frame.stored_trial_index, first.stored_trial_index)
        values = frame.hidden_mse.to_numpy()
        boots = np.array([(values[s].mean(), (values - reference)[s].mean()) for s in samples])
        limits = np.quantile(boots, [.025, .975], axis=0)
        rows.append(dict(method=name, hidden_mse=values.mean(), ci_low=limits[0, 0], ci_high=limits[1, 0],
            difference_from_reference=(values - reference).mean(), difference_ci_low=limits[0, 1],
            difference_ci_high=limits[1, 1]))
    pd.DataFrame(rows).to_csv(output / 'hidden_bin_metrics.csv', index=False)


def run(cfg):
    output = Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new comparison directory: {output}')
    output.mkdir(parents=True)
    (output / 'cache').mkdir()
    OmegaConf.save(cfg, output / 'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    data = prepare(cfg)
    fits = {}
    for name in METHODS:
        print(f'Fitting {name} clusters on training trials...', flush=True)
        centers, labels, curves = discover(data, name, data['train'], cfg, cfg.seed)
        if name != 'reference':
            centers, labels, curves = align_to_reference(centers, labels, curves, data['reference'])
        fits[name] = dict(centers=centers, labels=labels, curves=curves)
        np.savez_compressed(output / 'cache' / f'{name}_clusters.npz', **fits[name])
    sequences = pd.read_csv(Path(cfg.source) / 'local_response_validation/response_family_sequences.csv').set_index('id')
    expected = sequences.loc[data['units'].id, [f'trial_{i + 1}' for i in range(len(data['trials']))]].to_numpy().T - 1
    np.testing.assert_array_equal(fits['reference']['labels'], expected)
    evaluate(data, fits, cfg, output)
    bootstrap_stability(data, fits, cfg, output)
    from src.experiments.reconstruction.clustering_space_plots import plot_results
    plot_results(cfg)
    print(f'Completed comparison: {output}', flush=True)
