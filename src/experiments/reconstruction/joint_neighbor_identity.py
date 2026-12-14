"""Exhaustive joint-space kNN and identity enrichment against uniform sampling."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


@torch.inference_mode()
def exhaustive_neighbors(values, k, batch_size):
    """Scan every candidate in float32; exclude self and retain k smallest distances."""
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.as_tensor(values, dtype=torch.float32, device='cuda')
    x = x - x.mean(0)
    norm = (x * x).sum(1)
    indices = np.empty((len(x), k), dtype=np.int32)
    distances = np.empty((len(x), k), dtype=np.float32)
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        d2 = x[start:stop] @ x.T
        d2.mul_(-2).add_(norm[None]).add_(norm[start:stop, None]).clamp_(min=0)
        d2[torch.arange(stop-start, device='cuda'), torch.arange(start, stop, device='cuda')] = torch.inf
        near_dist, near_idx = torch.topk(d2, k, largest=False, sorted=True)
        indices[start:stop] = near_idx.cpu().numpy()
        distances[start:stop] = near_dist.sqrt().cpu().numpy()
        if start // batch_size % 10 == 0 or stop == len(x):
            print(f'Exhaustive neighbors: {stop:,}/{len(x):,} points', flush=True)
    if (indices == np.arange(len(x))[:, None]).any():
        raise ValueError('Self included in neighbors.')
    if (np.diff(np.sort(indices, axis=1), axis=1) == 0).any():
        raise ValueError('Duplicate neighbor index.')
    # Direct float64 distances verify selection independently for random anchors.
    verify = np.random.default_rng(42).choice(len(values), 12, replace=False)
    double_values = values.astype(np.float64)
    for i in verify:
        exact = np.linalg.norm(double_values - double_values[i], axis=1)
        exact[i] = np.inf
        threshold = np.partition(exact, k-1)[k-1]
        if exact[indices[i]].max() > threshold + 1e-5:
            raise ValueError(f'Nearest-neighbor check failed for point {i}.')
        np.testing.assert_allclose(distances[i], exact[indices[i]], rtol=1e-4, atol=1e-5)
    print('Verified random selections against direct float64 distances.', flush=True)
    return indices, distances


def run(source, k, batch_size):
    if k < 1 or batch_size < 1:
        raise ValueError('Neighbor count and batch size must be positive.')
    torch.set_num_threads(4)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    trials, units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, OmegaConf.create({'device': 'cuda'}))
    values = joint.reshape(-1, joint.shape[-1])
    n_trials, n_units = joint.shape[:2]
    total = len(values)
    if k >= total or not np.isfinite(values).all():
        raise ValueError('Invalid neighbor count or nonfinite representations.')
    output = source / f'joint_neighbor_identity_k{k}'
    cache = output / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    indices, distances = exhaustive_neighbors(values, k, batch_size)
    np.savez_compressed(cache / 'nearest_neighbors.npz', indices=indices, distances=distances,
                        checkpoint_epoch=checkpoint['epoch'], unit_ids=units.id.to_numpy(),
                        trial_indices=trials.stored_trial_index.to_numpy())
    neuron = np.tile(np.arange(n_units), n_trials)
    trial = np.repeat(np.arange(n_trials), n_units)
    same_neuron = (neuron[indices] == neuron[:, None]).sum(1)
    same_trial = (trial[indices] == trial[:, None]).sum(1)
    if np.any(same_neuron + same_trial > k):
        raise ValueError('Distinct neuron–trial points cannot share both identities.')
    frame = pd.DataFrame(dict(point_index=np.arange(total), unit_id=units.id.to_numpy()[neuron],
        trial_index=trials.stored_trial_index.to_numpy()[trial], condition=trials.condition.to_numpy()[trial],
        split=trials.split.to_numpy()[trial], same_neuron_count=same_neuron, same_trial_count=same_trial,
        neither_count=k-same_neuron-same_trial, mean_neighbor_distance=distances.mean(1)))
    frame.to_csv(output / 'point_neighbor_counts.csv', index=False)
    summaries, distributions = [], []
    for name, counts, matches in [('same_neuron', same_neuron, n_trials-1),
                                   ('same_trial', same_trial, n_units-1),
                                   ('neither', k-same_neuron-same_trial, total-1-(n_trials-1)-(n_units-1))]:
        probability = matches / (total-1)
        summaries.append(dict(identity=name, points=total, neighbors=k, mean_count=counts.mean(),
            median_count=np.median(counts), observed_neighbor_fraction=counts.mean()/k,
            random_expected_count=k*probability, enrichment=counts.mean()/(k*probability),
            fraction_with_any=(counts>0).mean(), random_fraction_with_any=1-hypergeom.pmf(0,total-1,matches,k)))
        observed_hist = np.bincount(counts, minlength=k+1) / total
        null_hist = hypergeom.pmf(np.arange(k+1),total-1,matches,k)
        for number in range(k+1):
            distributions.append(dict(identity=name, count=number, observed_fraction=observed_hist[number],
                                      random_expected_fraction=null_hist[number]))
    summary = pd.DataFrame(summaries)
    distribution = pd.DataFrame(distributions)
    summary.to_csv(output / 'summary.csv', index=False)
    distribution.to_csv(output / 'count_distributions.csv', index=False)
    for group in ['unit_id', 'trial_index']:
        frame.groupby(group)[['same_neuron_count', 'same_trial_count', 'neither_count']].mean().to_csv(
            output / f'mean_counts_by_{group}.csv')
    plot_distribution(distribution, summary, output, k)
    coordinates = pd.read_csv(source / 'latent_maps/joint_coordinates.csv')
    np.testing.assert_array_equal(coordinates.unit_id, frame.unit_id)
    np.testing.assert_array_equal(coordinates.stored_trial_index, frame.trial_index)
    plot_umap(coordinates, frame, output, k)
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Joint nearest-neighbor identity</title>'
        '<style>body{font:16px system-ui;max-width:1600px;margin:24px auto;padding:0 20px}img{width:100%}</style>'
        '<h1>Joint representation · Nearest-neighbor identity</h1>'
        f'<p>All {total:,} neuron–trial points; {k} Euclidean neighbors in the full 256D representation; self excluded. '
        'Random expectation samples distinct neighbors uniformly from all remaining points. This reference describes '
        'identity enrichment, not a significance test with independent neuron–trial samples.</p>'
        '<a href="neighbor_identity_distribution.png"><img src="neighbor_identity_distribution.png"></a>'
        '<a href="neighbor_identity_umap.png"><img src="neighbor_identity_umap.png"></a>'
        '<p><a href="point_neighbor_counts.csv">Per-point counts</a> · <a href="summary.csv">Summary</a></p>')
    print(summary.to_string(index=False), flush=True)
    print(output.resolve(), flush=True)


def plot_distribution(distribution, summary, output, k):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, constrained_layout=True)
    for ax, key, title, color in zip(axes, ['same_neuron', 'same_trial'],
                                    ['Same neuron', 'Same trial'], ['#237e9a', '#9467bd']):
        d = distribution[distribution.identity.eq(key)]
        s = summary[summary.identity.eq(key)].iloc[0]
        ax.bar(d['count']-.18, d.observed_fraction*100, width=.36, color=color, label='Observed neighbors')
        ax.bar(d['count']+.18, d.random_expected_fraction*100, width=.36, color='.8', label='Uniform random neighbors')
        ax.set(xticks=np.arange(k+1), xlabel=f'Matching neighbors out of {k}', title=title, ylim=(0, 105))
        ax.text(.98, .96, f'Mean: {s.mean_count:.2f} / {k}\nRandom: {s.random_expected_count:.3f} / {k}\n'
                f'{s.enrichment:.1f}× random expectation', transform=ax.transAxes, ha='right', va='top')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Neuron–trial points (%)')
    axes[1].legend(frameon=False, loc='center right')
    fig.suptitle(f'Joint representation · {k} nearest neighbors\n{int(summary.iloc[0].points):,} points · Full 256D Euclidean distance', fontsize=15)
    fig.savefig(output / 'neighbor_identity_distribution.png', dpi=180)
    plt.close(fig)


def plot_umap(coordinates, counts, output, k):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), constrained_layout=True)
    order = np.random.default_rng(42).permutation(len(counts))
    cmap = plt.get_cmap('viridis', k+1)
    norm = BoundaryNorm(np.arange(-.5, k+1.5), cmap.N)
    for ax, key, title in zip(axes, ['same_neuron_count', 'same_trial_count'], ['Same neuron', 'Same trial']):
        artist = ax.scatter(coordinates.umap_1.to_numpy()[order], coordinates.umap_2.to_numpy()[order],
            c=counts[key].to_numpy()[order], s=.8, cmap=cmap, norm=norm, linewidths=0)
        ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    bar = fig.colorbar(artist, ax=axes, location='bottom', shrink=.7, ticks=np.arange(k+1), pad=.05)
    bar.set_label(f'Matching neighbors out of {k}')
    fig.suptitle('Joint representation · Local identity concentration\nNeighbors calculated in 256D; displayed on the existing UMAP', fontsize=15)
    fig.savefig(output / 'neighbor_identity_umap.png', dpi=180)
    plt.close(fig)
