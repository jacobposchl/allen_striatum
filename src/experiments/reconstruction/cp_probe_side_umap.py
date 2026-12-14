"""Keep UMAP positions fixed and overlay outcome-contrast classifier sides."""
from pathlib import Path

import joblib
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
from src.experiments.reconstruction.cp_condition_umap import CONDITIONS, COLORS, draw


def render(frame, output, column, prefix, description, dpi, combined):
    points = frame.copy()
    points['cell_type'] = np.where(points[column].isna(), 'Unlabeled',
        np.where(points[column] >= .5, 'D2', 'D1'))
    labels = {'D1': 'D1 side', 'D2': 'D2 side', 'Unlabeled': 'No held-out label score'}
    handles = [Line2D([], [], linestyle='', marker='o', color=COLORS[label], label=labels[label])
        for label in ['D1', 'D2', 'Unlabeled'] if points.cell_type.eq(label).any()]
    title = 'December 10 · CP category-mean UMAP\nColor = neuron’s reward − omission probe decision'
    if combined:
        fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
        draw(ax, points)
        ax.legend(handles=handles, frameon=False)
        ax.set_title(title, fontsize=14)
        fig.supxlabel(description, fontsize=10)
        fig.savefig(output / f'{prefix}.png', dpi=dpi)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True, constrained_layout=True)
    for ax, condition in zip(axes.flat, CONDITIONS):
        draw(ax, points[points.condition.eq(condition)])
        ax.set_title(condition.replace('_', ' · ').title())
    axes[0, 0].legend(handles=handles, frameon=False, fontsize=9)
    fig.suptitle(title + '\n1 dot = 1 neuron averaged within 1 trial category', fontsize=14)
    fig.supxlabel(description, fontsize=10)
    fig.savefig(output / f'{prefix}_panels.png', dpi=dpi)
    plt.close(fig)


def run(cfg):
    source, coordinates = Path(cfg.source), Path(cfg.output)
    output = coordinates / 'probe_side'
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(coordinates / 'coordinates.csv')
    original_xy = frame[['umap_1', 'umap_2']].to_numpy().copy()
    package = joblib.load(cfg.probe)
    if Path(package['source_model']).resolve() != source.resolve():
        raise ValueError('Probe belongs to another source model.')
    torch.set_num_threads(int(cfg.cpu_threads))
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    units = pd.read_csv(directory / 'units.csv')
    trials = pd.read_csv(directory / 'trials.csv')
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    means = [joint[trials.condition.eq(c).to_numpy()].astype(float).mean(0) for c in CONDITIONS]
    contrast = .5 * (means[0] + means[1] - means[2] - means[3])
    reference = units.set_index('id').index.get_indexer(package['source_units'])
    if (reference < 0).any():
        raise ValueError('Missing probe training neurons.')
    np.testing.assert_allclose(contrast[reference], package['source_features'], atol=2e-5, rtol=2e-5)
    cp = units.ccf_acronym.eq('CP').to_numpy()
    classifier = package['classifier']
    np.testing.assert_array_equal(classifier.classes_, [0, 1])
    scores = pd.DataFrame({'unit_id': units.loc[cp, 'id'].to_numpy(),
        'recorded_cell_type': units.loc[cp, 'label'].to_numpy(),
        'full_fit_probability_d2': classifier.predict_proba(contrast[cp])[:, 1],
        'full_fit_margin': classifier.decision_function(contrast[cp])})
    scores['in_probe_training'] = scores.unit_id.isin(package['source_units'])
    predictions = pd.read_csv(source / 'cp_contrast_decoding/neuron_predictions.csv')
    held = predictions[(predictions.repeat == 0) & predictions.feature.eq('joint_outcome')]
    if held.unit_id.duplicated().any() or len(held) != len(reference):
        raise ValueError('Unexpected held-out score coverage.')
    scores['held_out_probability_d2'] = scores.unit_id.map(held.set_index('unit_id').probability_d2)
    for name in ['full_fit_probability_d2', 'full_fit_margin', 'in_probe_training', 'held_out_probability_d2']:
        frame[name] = frame.unit_id.map(scores.set_index('unit_id')[name])
    if frame.full_fit_probability_d2.isna().any() or frame.duplicated(['unit_id', 'condition']).any():
        raise ValueError('Missing or duplicated neuron scores.')
    np.testing.assert_array_equal(frame[['umap_1', 'umap_2']].to_numpy(), original_xy)
    scores.to_csv(output / 'neuron_probe_scores.csv', index=False)
    frame.to_csv(output / 'coordinates_with_scores.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    render(frame, output, 'full_fit_probability_d2', 'probe_side',
        'Fixed UMAP coordinates · Full-data probe: fitted labels + predictions for unlabeled neurons', int(cfg.dpi), True)
    render(frame, output, 'held_out_probability_d2', 'held_out_probe_side',
        'Fixed UMAP coordinates · Primary 5-fold held-out predictions · Gray: unlabeled neurons', int(cfg.dpi), False)
    print(f'UMAP coordinates unchanged: {len(frame)} points; {len(scores)} neurons.')
    print(scores.groupby('in_probe_training').full_fit_probability_d2.agg(['count', 'min', 'max']).to_string())
    print(f'Full-fit D2 side: {(scores.full_fit_margin >= 0).sum()}; D1 side: {(scores.full_fit_margin < 0).sum()}')
    print(output.resolve())
