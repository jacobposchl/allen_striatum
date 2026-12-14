"""Display the same chronological trials in joint space and observed spike counts."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


def run(source, unit_id):
    torch.set_num_threads(4)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    trials, units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    indices = np.flatnonzero(units.id.to_numpy() == unit_id)
    if len(indices) != 1:
        raise ValueError(f'Expected exactly one unit {unit_id}, found {len(indices)}.')
    n = int(indices[0])
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, OmegaConf.create({'device':'cuda'}))
    order = np.argsort(trials.onset_s.to_numpy(), kind='stable')
    trials = trials.iloc[order].reset_index(drop=True)
    vectors = joint[order, n].astype(float)
    norms = np.linalg.norm(vectors, axis=1)
    if (norms <= 0).any() or not np.isfinite(vectors).all():
        raise ValueError('Invalid joint vectors for cosine similarity.')
    normalized = vectors / norms[:, None]
    similarity = np.clip(normalized @ normalized.T, -1, 1)
    np.testing.assert_allclose(similarity, similarity.T, atol=1e-12)
    np.testing.assert_allclose(similarity.diagonal(), 1, atol=1e-12)
    data_cfg = checkpoint['config']['data']
    dt = data_cfg['response_bin_s']
    factor = round(dt / data_cfg['bin_size_s'])
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as data:
        counts = data['counts'][order, n].reshape(len(order), -1, factor).sum(-1)
    if counts.shape[1] != round((data_cfg['response_stop_s']-data_cfg['response_start_s'])/dt):
        raise ValueError('Response count shape does not match the alignment window.')
    output = source / 'neuron_similarity_activity'
    output.mkdir(exist_ok=True)
    metadata = trials[['stored_trial_index', 'condition', 'split', 'onset_s', 'bout_duration_s']].copy()
    metadata.insert(0, 'display_trial', np.arange(1, len(trials)+1))
    metadata.to_csv(output / f'unit_{unit_id}_trial_order.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), sharey=True, constrained_layout=True)
    extent = (.5, len(trials)+.5, len(trials)+.5, .5)
    sim = axes[0].imshow(similarity, cmap='viridis', vmin=similarity.min(), vmax=1,
                         interpolation='nearest', aspect='auto', extent=extent)
    axes[0].set(title='Joint-representation similarity', xlabel='Trial (chronological)', ylabel='Trial (chronological)')
    similarity_bar = fig.colorbar(sim, ax=axes[0], location='bottom', shrink=.85, pad=.10)
    similarity_bar.set_label('Cosine similarity')
    white_red = LinearSegmentedColormap.from_list('white_red',
        ['#ffffff', '#fee0d2', '#fc9272', '#de2d26', '#a50f15'])
    count_limit = max(int(counts.max()), 1)
    activity = axes[1].imshow(np.log1p(counts), cmap=white_red, vmin=0, vmax=np.log1p(count_limit),
        interpolation='nearest', aspect='auto',
        extent=(data_cfg['response_start_s'], data_cfg['response_stop_s'], len(trials)+.5, .5))
    axes[1].axvline(0, color='#368e41', lw=1)
    axes[1].set(title='Observed firing activity', xlabel='Time from lick-bout onset (s)', xticks=[-.5,0,1,2,3])
    activity_bar = fig.colorbar(activity, ax=axes[1], location='bottom', shrink=.85, pad=.10)
    ticks = MaxNLocator(nbins=5, integer=True).tick_values(0, count_limit)
    ticks = ticks[(ticks >= 0) & (ticks <= count_limit)]
    activity_bar.set_ticks(np.log1p(ticks), labels=[f'{tick:g}' for tick in ticks])
    activity_bar.set_label('Spikes per 100-ms bin (log colors)')
    trial_ticks = np.r_[1, np.arange(100, len(trials)-50, 100), len(trials)]
    axes[0].set_xticks(trial_ticks)
    axes[0].set_yticks(trial_ticks)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    unit = units.iloc[n]
    fig.suptitle(f'December 10 · Unit {unit_id} · {unit.ccf_acronym} · {unit.label}\n'
                 f'{len(trials)} trials · First trial at top · No trial averaging', fontsize=16)
    path = output / f'unit_{unit_id}_similarity_activity.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f'Unit {unit_id}: {len(trials)} chronological trials; cosine range {similarity.min():.4f}–1.0000.')
    print(path.resolve())
