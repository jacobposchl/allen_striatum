"""Joint-latent clustering stability and full-window observed family agreement."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import adjusted_rand_score, pairwise_distances, silhouette_score

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.gpu_kmeans import fit_kmeans
from src.experiments.reconstruction.response_family_sweep_plots import make_plots


def excluded_family_templates(shapes, valid, labels, grouping, k):
    """Average family responses after removing every member of each query group."""
    safe = np.where(valid[:, None], shapes, 0)
    sums = np.zeros((k, shapes.shape[1]))
    counts = np.bincount(labels, weights=valid.astype(float), minlength=k)
    np.add.at(sums, labels, safe)
    ids = grouping * k + labels
    group_sums = np.zeros((int(grouping.max() + 1) * k, shapes.shape[1]))
    group_counts = np.bincount(ids, weights=valid.astype(float), minlength=len(group_sums))
    np.add.at(group_sums, ids, safe)
    reference = sums[labels] - group_sums[ids]
    remaining = counts[labels] - group_counts[ids]
    reference = np.divide(reference, remaining[:, None], out=np.full_like(reference, np.nan),
                          where=remaining[:, None] > 0)
    templates = np.divide(sums, counts[:, None], out=np.full_like(sums, np.nan), where=counts[:, None] > 0)
    return reference, templates, counts


def family_agreement(shapes, valid, labels, grouping, k):
    """Correlate each response with its family mean excluding its whole trial/neuron."""
    reference, templates, counts = excluded_family_templates(shapes, valid, labels, grouping, k)
    reference -= reference.mean(1, keepdims=True)
    norms = np.linalg.norm(reference, axis=1) * np.linalg.norm(shapes, axis=1)
    supported = valid & np.isfinite(norms) & (norms > 1e-10)
    score = np.divide((reference * shapes).sum(1), norms,
                      out=np.full(len(shapes), np.nan), where=supported)
    return score, templates, counts


def summarize_agreement(scores, baseline, neuron, spikes, minimum, repeats, rng):
    rows, unit_rows = [], []
    for name, include in [('all_nonflat', np.ones(len(scores), bool)), ('1_to_5_spikes', spikes <= 5),
                           ('6_to_20_spikes', (spikes > 5) & (spikes <= 20)), ('over_20_spikes', spikes > 20)]:
        keep = include & np.isfinite(scores) & np.isfinite(baseline)
        frame = pd.DataFrame(dict(neuron=neuron[keep], r=scores[keep], baseline=baseline[keep]))
        grouped = frame.groupby('neuron').agg(r=('r', 'mean'), baseline=('baseline', 'mean'), pairs=('r', 'size'))
        grouped = grouped[grouped.pairs >= minimum]
        if grouped.empty:
            continue
        draws = rng.integers(0, len(grouped), (repeats, len(grouped)))
        lo, hi = np.quantile(np.median(grouped.r.to_numpy()[draws], axis=1), [.025, .975])
        rows.append(dict(activity_range=name, neurons=len(grouped), scored_pairs=int(grouped.pairs.sum()),
            median_neuron_r=grouped.r.median(), ci_low=lo, ci_high=hi,
            median_baseline_r=grouped.baseline.median(), median_paired_gain=(grouped.r-grouped.baseline).median(),
            median_pair_r=frame.r.median(), supported_pair_fraction=keep.sum()/include.sum()))
        if name == 'all_nonflat':
            unit_rows = grouped.reset_index().to_dict('records')
    return rows, unit_rows


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    torch.set_float32_matmul_precision('highest')
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    units, trials = pd.read_csv(directory / 'units.csv'), pd.read_csv(directory / 'trials.csv')
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as saved:
        counts = saved['counts'].reshape(len(trials), len(units), 35, 5).sum(-1).astype(float)
    observed = gaussian_filter1d(counts.reshape(-1, 35), cfg.smoothing_ms / 100, axis=-1)
    centered = observed - observed.mean(1, keepdims=True)
    scale = centered.std(1)
    valid = scale > 1e-10
    shapes = np.divide(centered, scale[:, None], out=np.zeros_like(centered), where=valid[:, None])
    spikes = counts.sum(-1).ravel()
    del counts
    neuron = np.tile(np.arange(len(units)), len(trials))
    trial = np.repeat(np.arange(len(trials)), len(units))
    blocks = trials.time_segment.to_numpy()[trial]
    unique_blocks = np.unique(blocks)
    rng = np.random.default_rng(cfg.seed)
    sample = np.sort(rng.choice(len(shapes), min(cfg.silhouette_points, len(shapes)), replace=False))
    flat = joint.reshape(-1, joint.shape[-1])
    distances = pairwise_distances(flat[sample], metric='euclidean', n_jobs=1)
    np.fill_diagonal(distances, 0)
    origin = flat.mean(0)
    features = torch.tensor(flat-origin, dtype=torch.float32, device=cfg.device)
    del joint, flat
    baseline = {name: family_agreement(shapes, valid, np.zeros(len(shapes), dtype=int), group, 1)[0]
                for name, group in [('leave_trial_out', trial), ('leave_neuron_out', neuron)]}
    block_draws = rng.choice(unique_blocks, (cfg.block_repeats, len(unique_blocks)), replace=True)
    pd.DataFrame(block_draws).to_csv(output/'bootstrap_blocks.csv', index=False)
    config = OmegaConf.create(OmegaConf.to_container(cfg))
    config.checkpoint_epoch = checkpoint['epoch']
    config.method = (
        'K-means on all 166314 original non-repulsion 256D joint neuron-trial points; no UMAP, '
        'PCA, feature scaling or task/cell labels used for fitting. Global centering preserves Euclidean distance. '
        'Ten k-means++ starts for reference fits; three starts per seed/block repeat. Full Lloyd iterations on GPU. '
        'Silhouette uses the same seeded uniform 4000-point sample for all K. '
        'ARI compares assignments of the identical full set of points after refitting with random seeds or '
        'recording-time-block bootstrap weights (ten original chronological segments sampled with replacement). '
        'This tests stability of the partition, not constancy of any neuron across trials. '
        'All 35 observed bins (-0.5 to +3s) are scored after Gaussian sigma100ms smoothing. '
        'Each nonflat observed curve is row-z-scored before empirical family averaging. Zero/flat curves '
        'remain in latent clustering but have undefined shape correlations. No hidden-bin masking. '
        'Family templates for each query exclude either every neuron in its trial or every trial from its neuron. '
        'The global-template baseline uses the same exclusion. Clustering itself uses all frozen embeddings; '
        'this is post hoc response agreement, not new end-to-end out-of-sample prediction. '
        'Scores average across pairs within neuron, with at least ten valid pairs, then median across neurons. '
        '95% intervals bootstrap neuron summaries, conditional on this recording. No claim that K labels '
        'represent the same family across different K fits.')
    OmegaConf.save(config, output/'config.yaml')
    assignments = pd.DataFrame(dict(unit_id=units.id.to_numpy()[neuron],
        stored_trial_index=trials.stored_trial_index.to_numpy()[trial]))
    stability, separation, agreements, neuron_rows, curves, sizes = [], [], [], [], [], []
    for k in cfg.clusters:
        started = time.monotonic()
        reference = fit_kmeans(features, int(k), cfg.seed, cfg.kmeans_n_init,
                               cfg.kmeans_max_iter, cfg.kmeans_tolerance)
        labels = reference['labels'].cpu().numpy()
        assignments[f'k{k}'] = labels + 1
        silhouette = silhouette_score(distances, labels[sample], metric='precomputed')
        family_sizes = np.bincount(labels, minlength=k)
        separation.append(dict(k=k, silhouette=silhouette, silhouette_points=len(sample),
            inertia_per_point=reference['inertia']/len(shapes), iterations=reference['iterations'],
            converged=reference['converged'], smallest_family_fraction=family_sizes.min()/len(shapes),
            largest_family_fraction=family_sizes.max()/len(shapes)))
        np.savez_compressed(output/'cache'/f'k{k}_centers.npz', centers=reference['centers'].cpu().numpy()+origin)
        for name, group in [('leave_trial_out', trial), ('leave_neuron_out', neuron)]:
            correlations, templates, active_counts = family_agreement(shapes, valid, labels, group, k)
            results, per_neuron = summarize_agreement(correlations, baseline[name], neuron, spikes,
                cfg.minimum_neuron_pairs, cfg.confidence_repeats, rng)
            agreements.extend(dict(k=k, exclusion=name, **row) for row in results)
            neuron_rows.extend(dict(k=k, exclusion=name, unit_id=int(units.iloc[row.pop('neuron')].id), **row)
                               for row in per_neuron)
            if name == 'leave_trial_out':
                for family in range(k):
                    chosen = labels == family
                    sizes.append(dict(k=k, family=family+1, pairs=int(chosen.sum()),
                        nonflat_pairs=int(active_counts[family]), fraction_nonflat=active_counts[family]/chosen.sum(),
                        neurons=len(np.unique(neuron[chosen])), trials=len(np.unique(trial[chosen]))))
                    for bin_index in range(35):
                        curves.append(dict(k=k, family=family+1, time_s=-.45+.1*bin_index,
                            mean_observed_z=templates[family,bin_index],
                            mean_observed_hz=observed[chosen,bin_index].mean()/.1))
        print(f'K={k} reference: silhouette={silhouette:.3f}; {time.monotonic()-started:.1f}s', flush=True)
        for mode, repeats in [('seed', cfg.seed_repeats), ('time_block', cfg.block_repeats)]:
            for repeat in range(repeats):
                weights = None
                if mode == 'time_block':
                    weights = torch.tensor(np.array([(block_draws[repeat]==b).sum() for b in unique_blocks])[blocks],
                                           dtype=torch.float32, device=cfg.device)
                alternate = fit_kmeans(features, int(k), cfg.seed+100+repeat, cfg.repeat_n_init,
                                       cfg.kmeans_max_iter, cfg.kmeans_tolerance, weights)
                ari = adjusted_rand_score(labels, alternate['labels'].cpu().numpy())
                stability.append(dict(k=k, mode=mode, repeat=repeat, adjusted_rand=ari,
                    iterations=alternate['iterations'], converged=alternate['converged']))
                if (repeat+1)%5 == 0:
                    print(f'K={k} {mode}: {repeat+1}/{repeats} repeats; {time.monotonic()-started:.0f}s', flush=True)
        assignments.to_csv(output/'assignments.csv', index=False)
        for filename, rows in [('separation', separation), ('stability', stability), ('response_agreement', agreements),
                               ('neuron_agreement', neuron_rows), ('family_templates', curves), ('family_sizes', sizes)]:
            pd.DataFrame(rows).to_csv(output/f'{filename}.csv', index=False)
        print(f'Completed K={k} in {time.monotonic()-started:.0f}s', flush=True)
    make_plots(output, config)
    from src.experiments.reconstruction.response_family_scores import run as score_families
    score_families(cfg)
    print(output.resolve(), flush=True)
