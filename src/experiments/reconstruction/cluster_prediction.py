"""Frozen latent clusters evaluated as training-derived response templates."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import pairwise_distances_argmin
from threadpoolctl import threadpool_limits


def response_templates(predictions, labels, k):
    """Average training predictions only; callers supply the training subset."""
    values = predictions.reshape(-1, predictions.shape[-1])
    labels = labels.ravel()
    if len(values) != len(labels) or set(np.unique(labels)) != set(range(k)):
        raise ValueError('Every cluster must contain training members')
    return np.stack([values[labels == group].mean(0, dtype=np.float64) for group in range(k)])


def block_errors(target, prediction, hidden, blocks):
    """Hidden-bin SSE and exposure per time block and neuron, accumulated in float64."""
    error = np.where(hidden, (target.astype(np.float64) - prediction) ** 2, 0)
    return (np.stack([error[blocks == block].sum((0, 2)) for block in np.unique(blocks)]),
            np.stack([hidden[blocks == block].sum((0, 2)) for block in np.unique(blocks)]))


def score_units(sse, counts, reference_sse):
    mse = sse / counts
    r2 = np.full(sse.shape, np.nan, dtype=np.float64)
    np.divide(sse, reference_sse, out=r2, where=reference_sse > 1e-10)
    return mse, 1 - r2


def prepare(cfg):
    import torch
    from src.common.checkpoints import load_checkpoint
    from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
    from src.experiments.reconstruction.pooled_data import load_cached
    from src.experiments.reconstruction.validation_data import validation_records

    source, cluster_source = Path(cfg.source), Path(cfg.cluster_source)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    training_cfg = OmegaConf.create(checkpoint['config'])
    torch.set_num_threads(cfg.cpu_threads)
    record = load_cached(training_cfg, source)[checkpoint['recording']]
    trials, units = record['trials'], record['units']
    cached_trials = pd.read_csv(cluster_source / 'cache/trials.csv')
    cached_units = pd.read_csv(cluster_source / 'cache/units.csv')
    pd.testing.assert_frame_equal(trials, cached_trials[trials.columns])
    pd.testing.assert_frame_equal(units, cached_units)
    provenance = pd.read_csv(cluster_source / 'cache/provenance.csv').iloc[0]
    if int(provenance.checkpoint_epoch) != checkpoint['epoch']:
        raise ValueError('Cluster sweep used a different checkpoint')
    identities, states = assemble_latents(source, checkpoint, trials, units)
    joint, reconstructed = decoder_features(checkpoint, identities, states, cfg)
    subsets = validation_records(record, training_cfg)
    train, held = [np.flatnonzero(trials.split.eq(split)) for split in ('train', 'validation')]
    for split, rows in [('train', train), ('validation', held)]:
        cached = np.load(cluster_source / f'cache/joint_{split}.npy', mmap_mode='r')
        np.testing.assert_array_equal(joint[rows].reshape(cached.shape), cached)
    validation = subsets['validation']
    target = validation['targets'].numpy()
    hidden = validation['diagnostic_mask'].numpy()
    blocks = validation['trials'].time_segment.to_numpy()
    sse, counts = block_errors(target, reconstructed[held], hidden, blocks)
    loss = (sse.sum(0) / counts.sum(0)).mean()
    expected = checkpoint['history'][-1]['validation_diagnostic_mse']
    np.testing.assert_allclose(loss, expected, rtol=2e-4, atol=2e-5)
    print(f'Best epoch {checkpoint["epoch"]}: reproduced validation MSE {loss:.6f}; '
          f'{len(train)} train / {len(held)} held-out trials, {len(units)} neurons.', flush=True)
    return dict(trials=trials, units=units, train=train, held=held, joint=joint,
                reconstructed=reconstructed, validation=validation, target=target, hidden=hidden,
                blocks=blocks, training_cfg=training_cfg, epoch=checkpoint['epoch'])


def run(cfg):
    if list(cfg.clusters) != list(range(2, 9)) or cfg.bootstrap_repeats < 100:
        raise ValueError('This analysis requires K=2–8 and at least 100 block resamples')
    output, cluster_source = Path(cfg.output), Path(cfg.cluster_source)
    if (output / 'summary.csv').exists():
        raise FileExistsError('Completed analysis exists; use --report-only or choose a new output')
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    with threadpool_limits(limits=cfg.cpu_threads):
        data = prepare(cfg)
        train, held, units = data['train'], data['held'], data['units']
        target, hidden, blocks = data['target'], data['hidden'], data['blocks']
        reconstructed, joint = data['reconstructed'], data['joint']
        reference = data['validation']['reference_mean'][None]
        rare = data['validation']['infrequent_response_group']
        reference_sse, counts = block_errors(target, reference, hidden, blocks)
        n_blocks = len(counts)
        rng = np.random.default_rng(cfg.seed)
        samples = rng.integers(n_blocks, size=(cfg.bootstrap_repeats, n_blocks))
        multiplicity = np.stack([np.bincount(row, minlength=n_blocks) for row in samples])
        bootstrap_counts = multiplicity @ counts
        bootstrap_reference = multiplicity @ reference_sse
        summary, per_unit, block_rows, curves, paired = [], [], [], [], []
        bootstraps = {}
        stability = pd.read_csv(cluster_source / 'kmeans/stability_summary.csv')
        stability = stability[stability.space.eq('joint')].set_index('k')
        stability_draws = pd.read_csv(cluster_source / 'kmeans/stability_resamples.csv')
        stability_draws = stability_draws[stability_draws.space.eq('joint')]
        times = (np.arange(target.shape[-1]) + .5) * data['training_cfg'].data.response_bin_s \
            + data['training_cfg'].data.response_start_s
        template_time_variance = ((reconstructed[held] - reconstructed[train].mean(0)) ** 2).mean()
        assignment_rows = pd.DataFrame(dict(
            stored_trial_index=np.repeat(data['trials'].stored_trial_index.to_numpy(), len(units)),
            unit_id=np.tile(units.id.to_numpy(), len(data['trials'])),
            split=np.repeat(data['trials'].split.to_numpy(), len(units))))
        for method, k in [('training_neuron_mean', 0), ('continuous_model', 0)] + \
                [(f'k{k}', k) for k in cfg.clusters]:
            compression_mse = np.nan
            if k:
                with np.load(cluster_source / f'kmeans/joint_k{k}_reference.npz') as cached:
                    centers, expected_labels = cached['centers'], cached['heldout_labels']
                labels = pairwise_distances_argmin(joint.reshape(-1, joint.shape[-1]), centers) \
                    .reshape(joint.shape[:2])
                np.testing.assert_array_equal(labels[held].ravel(), expected_labels)
                templates = response_templates(reconstructed[train], labels[train], k)
                prediction = templates[labels[held]]
                assignment_rows[method] = labels.ravel() + 1
                compression_mse = np.mean((prediction - reconstructed[held]) ** 2)
                for group in range(k):
                    selected = labels[held] == group
                    for index, time in enumerate(times):
                        scored = selected & hidden[..., index]
                        curves.append(dict(k=k, cluster=group + 1, time_s=time,
                            template=templates[group, index],
                            heldout_model_mean=reconstructed[held, :, index][selected].mean()
                                if selected.any() else np.nan,
                            heldout_hidden_mean=target[..., index][scored].mean() if scored.any() else np.nan,
                            hidden_count=int(scored.sum()), train_pairs=int((labels[train] == group).sum()),
                            validation_pairs=int(selected.sum())))
            else:
                prediction = reference if method == 'training_neuron_mean' else reconstructed[held]
            sse, _ = block_errors(target, prediction, hidden, blocks)
            mse, r2 = score_units(sse.sum(0), counts.sum(0), reference_sse.sum(0))
            boot_mse, boot_r2 = score_units(multiplicity @ sse, bootstrap_counts, bootstrap_reference)
            bootstraps[method] = dict(mse=boot_mse.mean(1), rare_mse=boot_mse[:, rare].mean(1),
                median_r2=np.nanmedian(boot_r2, axis=1), rare_median_r2=np.nanmedian(boot_r2[:, rare], axis=1))
            row = dict(method=method, k=k, mse=mse.mean(), median_r2=np.nanmedian(r2),
                rare_mse=mse[rare].mean(), rare_median_r2=np.nanmedian(r2[rare]),
                fraction_neurons_above_mean=np.mean(r2 > 0), compression_mse=compression_mse,
                model_variation_r2=1 - compression_mse / template_time_variance,
                checkpoint_epoch=data['epoch'], train_trials=len(train), validation_trials=len(held),
                neurons=len(units), infrequent_neurons=int(rare.sum()))
            for metric, values in bootstraps[method].items():
                row[f'{metric}_p025'], row[f'{metric}_p975'] = np.quantile(values, [.025, .975])
            if k:
                row.update(stability.loc[k].drop('space').to_dict())
            summary.append(row)
            for unit_index, unit in enumerate(units.itertuples()):
                per_unit.append(dict(method=method, k=k, unit_id=unit.id, region=unit.ccf_acronym,
                    cell_type=unit.label, infrequent_response=rare[unit_index], mse=mse[unit_index],
                    trial_variation_r2=r2[unit_index]))
                for block_index, block in enumerate(np.unique(blocks)):
                    block_rows.append(dict(method=method, time_segment=block, unit_id=unit.id,
                        squared_error=sse[block_index, unit_index], hidden_bins=counts[block_index, unit_index],
                        reference_squared_error=reference_sse[block_index, unit_index]))
            print(f'{method}: masked MSE={row["mse"]:.6f}, median trial R²={row["median_r2"]:.4f}, '
                  f'infrequent R²={row["rare_median_r2"]:.4f}', flush=True)

        summary_frame = pd.DataFrame(summary).set_index('method', drop=False)
        for k in cfg.clusters:
            method = f'k{k}'
            references = ['training_neuron_mean', 'continuous_model'] + ([f'k{k-1}'] if k > 2 else [])
            for comparator in references:
                row = dict(method=method, comparator=comparator)
                for metric in ('mse', 'rare_mse', 'median_r2', 'rare_median_r2'):
                    delta = bootstraps[method][metric] - bootstraps[comparator][metric]
                    row[f'delta_{metric}'] = summary_frame.loc[method, metric] - summary_frame.loc[comparator, metric]
                    row[f'delta_{metric}_p025'], row[f'delta_{metric}_p975'] = np.quantile(delta, [.025, .975])
                if comparator.startswith('k'):
                    previous = int(comparator[1:])
                    first = stability_draws[stability_draws.k.eq(k)].set_index('repeat').adjusted_rand
                    second = stability_draws[stability_draws.k.eq(previous)].set_index('repeat').adjusted_rand
                    delta = first - second
                    row.update(delta_ari_mean=delta.mean(), delta_ari_p025=delta.quantile(.025),
                               delta_ari_p975=delta.quantile(.975))
                paired.append(row)
        summary_frame.to_csv(output / 'summary.csv', index=False)
        pd.DataFrame(per_unit).to_csv(output / 'neuron_scores.csv', index=False)
        pd.DataFrame(block_rows).to_csv(output / 'block_errors.csv', index=False)
        pd.DataFrame(curves).to_csv(output / 'response_templates.csv', index=False)
        pd.DataFrame(paired).to_csv(output / 'paired_comparisons.csv', index=False)
        assignment_rows.to_csv(output / 'assignments.csv', index=False)
        print(f'Saved evaluation to {output}', flush=True)
