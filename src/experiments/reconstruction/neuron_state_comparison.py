"""Paired, identically scaled within-neuron similarity plots across models."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.neuron_states import fit_states
from src.experiments.reconstruction.neuron_state_gallery import preview


def run(cfg):
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.cpu_threads)
    threadpool_limits(limits=cfg.cpu_threads)
    results, statistics = [], []
    for name, path in cfg.sources.items():
        source = Path(path)
        checkpoint = load_checkpoint(source/'checkpoint_best.pt')
        directory = source/'recordings'/checkpoint['recording']
        trials = pd.read_csv(directory/'trials.csv')
        units = pd.read_csv(directory/'units.csv')
        unit_index = np.flatnonzero(units.id.eq(cfg.unit))
        if len(unit_index) != 1:
            raise ValueError(f'Expected exactly one unit {cfg.unit} in {source}')
        neuron = int(unit_index[0])
        static, trial_codes = assemble_latents(source, checkpoint, trials, units)
        joint, _ = decoder_features(checkpoint, static, trial_codes, cfg)
        order = np.argsort(trials.onset_s.to_numpy(), kind='stable')
        vectors = joint[order, neuron].copy()
        del joint
        trials = trials.iloc[order].reset_index(drop=True)
        with np.load(source/'cache'/f'{checkpoint["recording"]}.npz') as data:
            counts = data['counts'][order, neuron].reshape(len(trials), 35, 5).sum(-1)
        if results:
            pd.testing.assert_frame_equal(trials, results[0]['trials'])
            np.testing.assert_array_equal(counts, results[0]['counts'])
            pd.testing.assert_series_equal(units.iloc[neuron], results[0]['unit'])
        similarity, partitions, k, gap, error, silhouettes, threshold, gap_k = fit_states(
            vectors, cfg.max_states, cfg.gap_references, cfg.seed+cfg.unit, cfg.device)
        labels = partitions[k-1]
        upper = np.triu_indices(len(trials), 1)
        off_diagonal = similarity[upper]
        q05, q50, q95 = np.quantile(off_diagonal, [.05, .5, .95])
        row = dict(model=name, epoch=checkpoint['epoch'], trials=len(trials), states=k,
                   silhouette=silhouettes[k-1], null_threshold=threshold,
                   cosine_p05=q05, cosine_median=q50, cosine_p95=q95,
                   cosine_p95_minus_p05=q95-q05,
                   repulsion_weight=checkpoint['config']['geometry'].get('repulsion', {}).get('weight', 0))
        statistics.append(row)
        results.append(dict(name=name, similarity=similarity, labels=labels, counts=counts,
                            trials=trials, unit=units.iloc[neuron]))
        print(row, flush=True)
        pd.DataFrame(dict(k=np.arange(1, len(gap)+1), silhouette=silhouettes,
                          gap=gap, standard_error=error)).to_csv(output/f'{name}_state_scores.csv', index=False)
    limits = (min(result['similarity'].min() for result in results), 1.)
    for result in results:
        destination = output/result['name']
        destination.mkdir(exist_ok=True)
        preview(destination, result['unit'], result['trials'], result['counts'], result['similarity'],
                result['labels'], cfg, model_label=result['name'].replace('_', ' ').capitalize(),
                similarity_limits=limits)
    fig, axes = plt.subplots(1, len(results), figsize=(13, 6.5), layout='constrained')
    ticks = np.linspace(0, len(trials)-1, 5).round().astype(int)
    for ax, result in zip(axes, results):
        im = ax.imshow(result['similarity'], cmap='viridis', vmin=limits[0], vmax=limits[1],
                       interpolation='nearest', aspect='equal')
        ax.set(title=result['name'].replace('_', ' ').capitalize(), xlabel='Trials · chronological')
        ax.set_xticks(ticks, labels=trials.stored_trial_index.to_numpy()[ticks]+1)
        ax.set_yticks(ticks, labels=trials.stored_trial_index.to_numpy()[ticks]+1)
    axes[0].set_ylabel('Trials · chronological')
    fig.colorbar(im, ax=axes, location='bottom', shrink=.65, label='Joint-latent cosine similarity · shared scale')
    fig.suptitle(f'December 10 · Unit {cfg.unit} · Repulsion comparison', fontsize=18)
    fig.savefig(output/'similarity_comparison.png', dpi=cfg.dpi)
    plt.close(fig)
    pd.DataFrame(statistics).to_csv(output/'comparison.csv', index=False)
    assignments = pd.DataFrame(dict(trial=trials.stored_trial_index+1))
    for result in results:
        assignments[result['name']] = result['labels']
    assignments.to_csv(output/'trial_states.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    print('State agreement ARI:', adjusted_rand_score(results[0]['labels'], results[1]['labels']), flush=True)
    print(output.resolve(), flush=True)
