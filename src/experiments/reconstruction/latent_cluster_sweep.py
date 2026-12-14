"""Full-dimensional cluster stability and density hierarchy with frozen neural weights."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.cluster._hdbscan.hdbscan import tree_to_labels
from sklearn.metrics import adjusted_rand_score, rand_score, silhouette_score
from threadpoolctl import threadpool_limits


def prepare(cfg):
    import torch
    from src.common.checkpoints import load_checkpoint
    from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features

    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    cache = output / 'cache'
    cache.mkdir()
    OmegaConf.save(cfg, output / 'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    key = checkpoint['recording']
    trials = pd.read_csv(source / 'recordings' / key / 'trials.csv')
    units = pd.read_csv(source / 'recordings' / key / 'units.csv')
    identities, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identities, states, cfg)
    for space, values in [('trial', states), ('joint', joint)]:
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite latent features')
        for split in ('train', 'validation'):
            selected = trials.split.eq(split).to_numpy()
            np.save(cache / f'{space}_{split}.npy', values[selected].reshape(-1, values.shape[-1]))
    trials.rename_axis('row_index').to_csv(cache / 'trials.csv')
    units.to_csv(cache / 'units.csv', index=False)
    pd.DataFrame([dict(checkpoint_epoch=checkpoint['epoch'], checkpoint=str(source / 'checkpoint_best.pt'),
                       trials=len(trials), neurons=len(units))]).to_csv(cache / 'provenance.csv', index=False)
    train = trials[trials.split.eq('train')]
    blocks = np.unique(train.time_segment)
    rng = np.random.default_rng(cfg.seed + 1000)
    samples = rng.choice(blocks, (cfg.kmeans.repeats, len(blocks)), replace=True)
    pd.DataFrame(samples).rename_axis('repeat').to_csv(cache / 'sampled_blocks.csv')
    print(f'Prepared checkpoint {checkpoint["epoch"]}: {len(train)} training trials, {len(units)} neurons.', flush=True)


def kmeans_job(config, space, k):
    cfg = OmegaConf.create(config)
    output, started = Path(cfg.output), time.monotonic()
    cache = output / 'cache'
    x = np.load(cache / f'{space}_train.npy', mmap_mode='r')
    test = np.load(cache / f'{space}_validation.npy', mmap_mode='r')
    trials = pd.read_csv(cache / 'trials.csv')
    blocks = trials.loc[trials.split.eq('train'), 'time_segment'].to_numpy()
    samples = pd.read_csv(cache / 'sampled_blocks.csv', index_col=0).to_numpy()
    units = len(pd.read_csv(cache / 'units.csv'))
    with threadpool_limits(limits=cfg.worker_threads):
        model = KMeans(n_clusters=k, n_init=cfg.kmeans.n_init, max_iter=cfg.kmeans.max_iter,
                       random_state=cfg.seed).fit(x)
        reference = model.predict(test)
        counts = np.bincount(reference, minlength=k)
        separation = silhouette_score(test, reference, sample_size=min(4000, len(test)),
                                      random_state=cfg.seed) if 1 < len(np.unique(reference)) < len(test) else np.nan
        summary = dict(space=space, k=k, silhouette=separation, train_inertia_per_point=model.inertia_ / len(x),
                       smallest_cluster_fraction=counts.min() / len(test), largest_cluster_fraction=counts.max() / len(test))
        np.savez_compressed(output / 'kmeans' / f'{space}_k{k}_reference.npz',
                            centers=model.cluster_centers_, heldout_labels=reference)
        records = []
        for repeat, sample in enumerate(samples):
            if k == 1:
                candidate = reference
            else:
                weights = np.array([(sample == block).sum() for block in blocks])
                if space == 'joint':
                    weights = np.repeat(weights, units)
                included = weights > 0
                alternate = KMeans(n_clusters=k, n_init=cfg.kmeans.n_init, max_iter=cfg.kmeans.max_iter,
                                   random_state=cfg.seed + repeat + 1).fit(x[included], sample_weight=weights[included])
                candidate = alternate.predict(test)
            records.append(dict(space=space, k=k, repeat=repeat,
                adjusted_rand=adjusted_rand_score(reference, candidate), rand=rand_score(reference, candidate)))
        pd.DataFrame(records).to_csv(output / 'kmeans' / f'{space}_k{k}_resamples.csv', index=False)
    print(f'Completed {space} K={k}: mean ARI={np.mean([r["adjusted_rand"] for r in records]):.3f}; '
          f'{time.monotonic()-started:.0f}s', flush=True)
    return records, summary


def kmeans_sweep(cfg):
    output = Path(cfg.output) / 'kmeans'
    output.mkdir(exist_ok=False)
    records, summaries = [], []
    with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(kmeans_job, OmegaConf.to_container(cfg), space, int(k))
                   for k in cfg.kmeans.clusters for space in ('trial', 'joint')]
        for future in as_completed(futures):
            rows, summary = future.result()
            records.extend(rows)
            summaries.append(summary)
            pd.DataFrame(records).to_csv(output / 'stability_resamples.csv', index=False)
            pd.DataFrame(summaries).to_csv(output / 'cluster_separation.csv', index=False)
    rows = []
    for (space, k), group in pd.DataFrame(records).groupby(['space', 'k']):
        item = dict(space=space, k=k)
        for metric in ('adjusted_rand', 'rand'):
            values = group[metric]
            item.update({f'{metric}_mean': values.mean(), f'{metric}_median': values.median(),
                         f'{metric}_p025': values.quantile(.025), f'{metric}_p975': values.quantile(.975)})
        rows.append(item)
    pd.DataFrame(rows).to_csv(output / 'stability_summary.csv', index=False)
    print('Completed KMeans sweep.', flush=True)


def density_summary(labels):
    assigned = labels >= 0
    sizes = np.bincount(labels[assigned]) if assigned.any() else np.array([], int)
    return dict(clusters=len(sizes), noise_fraction=1 - assigned.mean(),
                smallest_cluster=int(sizes.min()) if len(sizes) else 0,
                largest_cluster_fraction=sizes.max() / len(labels) if len(sizes) else 0.)


def hdbscan_sweep(cfg):
    output, cache = Path(cfg.output) / 'hdbscan', Path(cfg.output) / 'cache'
    output.mkdir(exist_ok=False)
    trials = pd.read_csv(cache / 'trials.csv')
    train = trials[trials.split.eq('train')].reset_index(drop=True)
    units = pd.read_csv(cache / 'units.csv')
    rng = np.random.default_rng(cfg.seed)
    all_grid, stability, cluster_sizes = [], [], []
    with threadpool_limits(limits=cfg.cpu_threads):
        for space in ('trial', 'joint'):
            x = np.load(cache / f'{space}_train.npy', mmap_mode='r')
            if space == 'joint':
                selected = np.sort(np.concatenate([rng.choice(len(train), cfg.hdbscan.joint_trials_per_neuron,
                    replace=False) * len(units) + neuron for neuron in range(len(units))]))
                trial_rows, neuron_rows = selected // len(units), selected % len(units)
                full_rows = train.row_index.to_numpy()[trial_rows] * len(units) + neuron_rows
            else:
                selected = np.arange(len(train))
                trial_rows = selected
                full_rows = train.row_index.to_numpy()
            values = np.asarray(x[selected], dtype=np.float64)
            frame = pd.read_csv(Path(cfg.source) / 'latent_umaps' / f'{space}_coordinates.csv').iloc[full_rows].copy()
            assert frame.split.eq('train').all()
            frame['training_feature_row'] = selected
            blocks = train.time_segment.to_numpy()[trial_rows]
            frame['time_segment'] = blocks
            cluster_sizes_grid = list(cfg.hdbscan[f'{space}_min_cluster_sizes'])
            samples_grid = list(cfg.hdbscan[f'{space}_min_samples'])
            default_size, default_samples = cluster_sizes_grid[1], samples_grid[1]
            base_model = None
            for min_samples in samples_grid:
                print(f'HDBSCAN {space}: {values.shape}, min_samples={min_samples}', flush=True)
                model = HDBSCAN(min_cluster_size=default_size, min_samples=min_samples,
                    algorithm='brute', n_jobs=cfg.cpu_threads, copy=True).fit(values)
                tree = model._single_linkage_tree_
                # Reuse the exact density hierarchy for different cluster selections.
                for min_size in cluster_sizes_grid:
                    for method in ('eom', 'leaf'):
                        labels, probabilities = tree_to_labels(tree, min_size, method, False, 0., None)
                        if min_size == default_size and method == 'eom':
                            np.testing.assert_array_equal(labels, model.labels_)
                        name = f'mcs{min_size}_ms{min_samples}_{method}'
                        frame[name] = labels
                        summary = dict(space=space, min_cluster_size=min_size, min_samples=min_samples,
                                       selection=method, points=len(values), **density_summary(labels))
                        all_grid.append(summary)
                        for label in np.unique(labels[labels >= 0]):
                            chosen = labels == label
                            cluster_sizes.append(dict(space=space, setting=name, cluster=label,
                                points=int(chosen.sum()), mean_membership_strength=float(probabilities[chosen].mean())))
                if min_samples == default_samples:
                    base_model = model
                    linkage = np.column_stack([tree[name] for name in tree.dtype.names])
                    np.save(output / f'{space}_linkage.npy', linkage)
                pd.DataFrame(all_grid).to_csv(output / 'parameter_grid.csv', index=False)
            frame.to_csv(output / f'{space}_assignments.csv', index=False)
            reference = base_model.labels_
            # Without-replacement block subsampling avoids duplicate-point density artifacts.
            subsample_rng = np.random.default_rng(cfg.seed + 2000)
            for repeat in range(cfg.hdbscan.subsamples):
                chosen_blocks = subsample_rng.choice(np.unique(blocks), cfg.hdbscan.retained_blocks, replace=False)
                included = np.isin(blocks, chosen_blocks)
                candidate = HDBSCAN(min_cluster_size=default_size, min_samples=default_samples,
                    algorithm='brute', n_jobs=cfg.cpu_threads, copy=True).fit_predict(values[included])
                ref = reference[included]
                common = (ref >= 0) & (candidate >= 0)
                valid = common.sum() > 1 and len(np.unique(ref[common])) > 1 and len(np.unique(candidate[common])) > 1
                summary = density_summary(candidate)
                stability.append(dict(space=space, repeat=repeat, points=int(included.sum()),
                    ari_including_noise=adjusted_rand_score(ref, candidate),
                    ari_common_assigned=adjusted_rand_score(ref[common], candidate[common]) if valid else np.nan,
                    common_assigned_fraction=common.mean(), **summary))
                pd.DataFrame(stability).to_csv(output / 'block_subsampling.csv', index=False)
                print(f'HDBSCAN {space} block subsample {repeat+1}/{cfg.hdbscan.subsamples}; '
                      f'{summary["clusters"]} clusters, {summary["noise_fraction"]:.1%} noise', flush=True)
    pd.DataFrame(cluster_sizes).to_csv(output / 'cluster_sizes.csv', index=False)
    print('Completed HDBSCAN sweep.', flush=True)


def hdbscan_controls(cfg):
    """Check smaller density groups and a single-root-cluster control on the same sample."""
    output = Path(cfg.output)
    frame = pd.read_csv(output / 'hdbscan/joint_assignments.csv')
    features = np.load(output / 'cache/joint_train.npy', mmap_mode='r')
    x = np.asarray(features[frame.training_feature_row.to_numpy()], dtype=np.float64)
    rows, assignments = [], frame[['unit_id', 'stored_trial_index', 'umap_1', 'umap_2']].copy()
    with threadpool_limits(limits=cfg.cpu_threads):
        for samples in cfg.hdbscan.extra_joint_min_samples:
            model = HDBSCAN(min_cluster_size=20, min_samples=samples, algorithm='brute',
                            n_jobs=cfg.cpu_threads, copy=True).fit(x)
            if samples == cfg.hdbscan.extra_joint_min_samples[0]:
                tree = model._single_linkage_tree_
                np.save(output / 'hdbscan/joint_small_group_linkage.npy',
                        np.column_stack([tree[name] for name in tree.dtype.names]))
            for size in cfg.hdbscan.extra_joint_min_cluster_sizes:
                for method in ('eom', 'leaf'):
                    labels, _ = tree_to_labels(model._single_linkage_tree_, size, method, False, 0., None)
                    name = f'mcs{size}_ms{samples}_{method}'
                    assignments[name] = labels
                    rows.append(dict(min_cluster_size=size, min_samples=samples, selection=method,
                                     allow_single_cluster=False, **density_summary(labels)))
            if samples == cfg.hdbscan.joint_min_samples[1]:
                labels, _ = tree_to_labels(model._single_linkage_tree_, cfg.hdbscan.joint_min_cluster_sizes[1],
                                           'eom', True, 0., None)
                assignments['single_cluster_allowed'] = labels
                rows.append(dict(min_cluster_size=cfg.hdbscan.joint_min_cluster_sizes[1], min_samples=samples,
                    selection='eom', allow_single_cluster=True, **density_summary(labels)))
    pd.DataFrame(rows).to_csv(output / 'hdbscan/smaller_group_controls.csv', index=False)
    assignments.to_csv(output / 'hdbscan/smaller_group_assignments.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
