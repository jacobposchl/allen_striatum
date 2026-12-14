"""Exact Euclidean neighbors in the full decoder representation, with response curves."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


def shape_correlation(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def run(source, seed, neighbors):
    torch.set_num_threads(4)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    trials, units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, predicted = decoder_features(checkpoint, identity, states, OmegaConf.create({'device': 'cuda'}))
    flat = joint.reshape(-1, joint.shape[-1])
    if not 1 <= neighbors < len(flat):
        raise ValueError('Neighbor count must be positive and smaller than the population.')
    anchor = int(np.random.default_rng(seed).integers(len(flat)))
    distances = np.linalg.norm(flat.astype(np.float64) - flat[anchor], axis=1)
    distances[anchor] = np.inf
    nearest = np.argsort(distances, kind='stable')[:neighbors]
    selected = np.r_[anchor, nearest]
    t, n = np.unravel_index(selected, joint.shape[:2])
    train_cfg = checkpoint['config']['data']
    dt = train_cfg['response_bin_s']
    factor = round(dt / train_cfg['bin_size_s'])
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as cache:
        counts = cache['counts'][t, n].reshape(len(selected), -1, factor).sum(-1)
        baseline = cache['baseline_hz'][t, n]
        scale = cache['scale_hz'][n]
    rates = counts / dt
    observed = (rates - baseline[:, None]) / scale[:, None]
    reconstructed = predicted[t, n].astype(float)
    reconstructed_rates = reconstructed * scale[:, None] + baseline[:, None]
    records = []
    for rank, (trial, neuron) in enumerate(zip(t, n)):
        records.append(dict(rank=rank, role='anchor' if rank == 0 else 'neighbor',
            unit_id=int(units.iloc[neuron].id), trial_index=int(trials.iloc[trial].stored_trial_index),
            condition=trials.iloc[trial].condition, split=trials.iloc[trial].split,
            region=units.iloc[neuron].ccf_acronym, cell_type=units.iloc[neuron].label,
            recording_minute=trials.iloc[trial].onset_s / 60, bout_duration_s=trials.iloc[trial].bout_duration_s,
            distance=0 if rank == 0 else distances[selected[rank]],
            same_neuron=bool(neuron == n[0]), same_trial=bool(trial == t[0]),
            spikes=int(counts[rank].sum()),
            reconstructed_shape_r=shape_correlation(reconstructed[0], reconstructed[rank]),
            observed_shape_r=shape_correlation(observed[0], observed[rank]),
            reconstructed_rmse=float(np.sqrt(np.mean((reconstructed[0] - reconstructed[rank]) ** 2))),
            observed_rmse=float(np.sqrt(np.mean((observed[0] - observed[rank]) ** 2)))))
    metadata = pd.DataFrame(records)
    output = source / f'joint_neighbors_seed{seed}'
    output.mkdir(exist_ok=True)
    metadata.to_csv(output / 'neighbors.csv', index=False)
    times = train_cfg['response_start_s'] + (np.arange(counts.shape[1]) + .5) * dt
    curves = []
    for rank in range(len(selected)):
        curves.append(pd.DataFrame(dict(rank=rank, time_s=times, observed_normalized=observed[rank],
                        reconstructed_normalized=reconstructed[rank], observed_hz=rates[rank],
                        reconstructed_hz=reconstructed_rates[rank])))
    pd.concat(curves, ignore_index=True).to_csv(output / 'response_curves.csv', index=False)
    plot_curves(metadata, times, observed, reconstructed, output)
    # Save the same individual traces in Hz for inspecting absolute firing rates.
    plot_curves(metadata, times, rates, reconstructed_rates, output, raw=True)
    neighbor_rows = metadata.iloc[1:]
    print(metadata.to_string(index=False), flush=True)
    print(f'Same neuron: {neighbor_rows.same_neuron.sum()}/{neighbors}; same trial: {neighbor_rows.same_trial.sum()}/{neighbors}', flush=True)
    print(f'Median shape r: reconstructed {neighbor_rows.reconstructed_shape_r.median():.3f}; observed {neighbor_rows.observed_shape_r.median():.3f}', flush=True)
    print(output.resolve(), flush=True)


def plot_curves(metadata, times, observed, reconstructed, output, raw=False):
    count = len(metadata)
    columns = 4
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(16, 3.0 * rows), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, row in zip(axes.flat, metadata.itertuples(index=False)):
        i = row.rank
        ax.step(times, observed[i], where='mid', color='.65', lw=1.2, label='Observed')
        ax.plot(times, reconstructed[i], color='#237e9a', lw=2, label='Reconstructed')
        if i:
            ax.plot(times, reconstructed[0], '--', color='black', lw=1.2, label='Anchor reconstruction')
        ax.axvline(0, color='#368e41', lw=.8, alpha=.8)
        ax.axvline(row.bout_duration_s, color='#8e44ad', lw=.8, alpha=.6)
        ax.axhline(0, color='.8', lw=.6)
        label = 'Anchor' if not i else f'Neighbor {i}'
        ax.set_title(f'{label} · Unit {row.unit_id} · Trial {row.trial_index}\n'
                     f'{row.condition.replace("_", " · ").title()} · {row.spikes} spikes', fontsize=10)
        ax.set_xlim(-.5, 3)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    handles, labels = axes.flat[1].get_legend_handles_labels()
    handles += [Line2D([], [], color='#368e41', lw=1), Line2D([], [], color='#8e44ad', lw=1)]
    labels += ['Bout onset', 'Bout offset']
    if count < rows * columns:
        axes.flat[count].legend(handles, labels, loc='center', frameon=False)
    else:
        axes.flat[0].legend(handles, labels, fontsize=7, frameon=False)
    fig.supxlabel('Time from lick-bout onset (s)')
    fig.supylabel('Firing rate (Hz)' if raw else 'Baseline-relative firing / neuron scale')
    fig.suptitle(f'Non-repulsion joint representation · Random anchor and {count-1} nearest neighbors\n'
                 'Full 256D Euclidean distance · 100-ms bins · No trial averaging', fontsize=15)
    fig.savefig(output / ('neighbor_responses_hz.png' if raw else 'neighbor_responses.png'), dpi=170)
    plt.close(fig)
    if raw:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, constrained_layout=True)
    colors = plt.get_cmap('tab10')(np.arange(count - 1) % 10)
    for ax, values, title in zip(axes, [observed, reconstructed], ['Observed responses', 'Reconstructed responses']):
        for i in range(1, count):
            ax.plot(times, values[i], color=colors[i-1], lw=1, alpha=.65)
        ax.plot(times, values[0], color='black', lw=2.5, label='Random anchor')
        ax.axvline(0, color='#368e41', lw=1)
        ax.axhline(0, color='.7', lw=.7)
        ax.set(title=title, xlabel='Time from lick-bout onset (s)', xlim=(-.5, 3))
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Baseline-relative firing / neuron scale')
    axes[1].legend(frameon=False)
    fig.suptitle(f'Random anchor (black) and its {count-1} nearest neighbors (colors)\nIndependent y-axis ranges; same normalized response units', fontsize=14)
    fig.savefig(output / 'neighbor_response_overlay.png', dpi=180)
    plt.close(fig)
