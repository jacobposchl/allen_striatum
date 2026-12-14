"""Outcome distances in the full latent space or along the saved probe axis."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist, squareform

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    ordered = pd.read_csv(cfg.row_order)
    if ordered.unit_id.duplicated().any() or np.any(np.diff(ordered.full_fit_margin) < 0):
        raise ValueError('Expected unique neurons in ascending probe order.')
    torch.set_num_threads(int(cfg.cpu_threads))
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    units, trials = pd.read_csv(directory / 'units.csv'), pd.read_csv(directory / 'trials.csv')
    if set(ordered.unit_id) != set(units.loc[units.ccf_acronym.eq('CP'), 'id']):
        raise ValueError('Order must include exactly the CP neurons.')
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    conditions = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
    masks = [trials.condition.eq(c).to_numpy() for c in conditions]
    if not all(mask.any() for mask in masks):
        raise ValueError('Every choice/outcome condition must be present.')
    means = [joint[mask].astype(float).mean(0) for mask in masks]
    contrasts = .5 * (means[0] + means[1] - means[2] - means[3])
    reference = pd.read_csv(source / 'cell_type_decoding/neurons.csv')
    reference_rows = units.set_index('id').index.get_indexer(reference.id)
    if (reference_rows < 0).any():
        raise ValueError('Missing decoding reference neurons.')
    with np.load(source / 'cell_type_decoding/cache/features.npz') as saved:
        np.testing.assert_allclose(contrasts[reference_rows], saved['joint_contrasts'][:, 256:512],
            atol=2e-5, rtol=2e-5)
    rows = units.set_index('id').index.get_indexer(ordered.unit_id)
    np.testing.assert_array_equal(units.iloc[rows].label.to_numpy(), ordered.recorded_cell_type.to_numpy())
    values = contrasts[rows]
    scaled = cfg.get('probe') is not None
    axis_only = bool(cfg.get('axis_only', False))
    if axis_only and not scaled:
        raise ValueError('Probe-axis distances require the saved probe and scaler.')
    if scaled:
        package = joblib.load(cfg.probe)
        if Path(package['source_model']).resolve() != source.resolve():
            raise ValueError('Probe belongs to a different reconstruction model.')
        source_rows = units.set_index('id').index.get_indexer(package['source_units'])
        if (source_rows < 0).any():
            raise ValueError('Missing probe training neurons.')
        np.testing.assert_allclose(contrasts[source_rows], package['source_features'], atol=2e-5, rtol=2e-5)
        classifier = package['classifier']
        np.testing.assert_allclose(classifier.decision_function(values), ordered.full_fit_margin,
            atol=2e-5, rtol=2e-5)
        scaler = classifier.named_steps['standardscaler']
        values = scaler.transform(values)
        np.testing.assert_allclose(values, (contrasts[rows] - scaler.mean_) / scaler.scale_, atol=1e-12)
        print(f'Applied saved scaler fitted on {len(source_rows)} labeled CP neurons; no refitting.')
    if axis_only:
        linear = classifier.named_steps['logisticregression']
        weight = linear.coef_[0]
        norm = np.linalg.norm(weight)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError('Probe must have a finite, nonzero direction.')
        # Signed distance from the decision hyperplane in standardized space.
        positions = (values @ weight + linear.intercept_[0]) / norm
        np.testing.assert_allclose(positions * norm, ordered.full_fit_margin, atol=2e-5, rtol=2e-5)
        values = positions[:, None]
        position_table = ordered.copy()
        position_table['probe_axis_position'] = positions
        position_table.to_csv(output / 'neuron_axis_positions.csv', index=False)
    distances = squareform(pdist(values, metric='euclidean'))
    if axis_only:
        np.testing.assert_allclose(distances, np.abs(positions[:, None] - positions[None, :]), atol=1e-12)
    if not np.isfinite(distances).all():
        raise ValueError('Nonfinite distances.')
    np.testing.assert_array_equal(distances, distances.T)
    np.testing.assert_array_equal(np.diag(distances), np.zeros(len(rows)))
    matrix = pd.DataFrame(distances, index=ordered.unit_id, columns=ordered.unit_id)
    matrix.index.name = 'unit_id'
    matrix.to_csv(output / 'euclidean_distance.csv')
    OmegaConf.save(cfg, output / 'config.yaml')
    colors = {'D1': '#2860ed', 'D2': '#dc8000', 'Unlabeled': '#d3d8e1'}
    codes = ordered.recorded_cell_type.map({label: i for i, label in enumerate(colors)})
    if codes.isna().any():
        raise ValueError('Unexpected cell-type label.')
    n = len(rows)
    fig, ax = plt.subplots(figsize=(10, 9))
    extent = [.5, n + .5, n + .5, .5]
    artist = ax.imshow(distances, cmap='viridis', interpolation='nearest', vmin=0,
        vmax=distances.max(), extent=extent, aspect='equal')
    top = ax.inset_axes([0, 1.012, 1, .016])
    top.imshow(codes.to_numpy()[None, :], cmap=ListedColormap(list(colors.values())),
        vmin=-.5, vmax=2.5, aspect='auto', interpolation='nearest', extent=[.5, n + .5, 0, 1])
    top.set_axis_off()
    left = ax.inset_axes([-.028, 0, .016, 1])
    left.imshow(codes.to_numpy()[:, None], cmap=ListedColormap(list(colors.values())),
        vmin=-.5, vmax=2.5, aspect='auto', interpolation='nearest', extent=[0, 1, n + .5, .5])
    left.set_axis_off()
    ax.set(xticks=[1, 50, 100, 150, n], yticks=[1, 50, 100, 150, n],
        xlabel='Neuron rank by probe score', ylabel='Neuron rank by probe score')
    ax.tick_params(axis='y', pad=18)
    ax.yaxis.labelpad = 12
    title = ('December 10 · CP outcome distance after probe scaling' if scaled else
             'December 10 · CP reward − omission latent distance')
    if axis_only:
        title = 'December 10 · CP distance along the D1/D2 probe axis'
    fig.suptitle(title, fontsize=17, y=.98)
    fig.text(.5, .93, 'Same 202 neurons on both axes · D1 side first → D2 side last', ha='center', fontsize=12)
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in colors.items()],
        loc='upper center', bbox_to_anchor=(.5, .906), ncol=3, frameon=False)
    fig.subplots_adjust(left=.13, right=.82, bottom=.13, top=.84)
    color_axis = fig.add_axes([.86, .22, .022, .53])
    label = 'Scaled Euclidean distance · lower = more similar' if scaled else 'Euclidean distance · lower = more similar'
    if axis_only:
        label = 'Distance along unit probe axis · lower = more similar'
    fig.colorbar(artist, cax=color_axis, label=label)
    fig.savefig(output / 'cp_probe_ordered_outcome_distance.png', dpi=int(cfg.dpi))
    plt.close(fig)
    print(f'{n} neurons × {values.shape[1]} latent dimensions; {"probe-scaled" if scaled else "native"} Euclidean distance.')
    print(f'Off-diagonal distance range: {pdist(values).min():.4f}–{pdist(values).max():.4f}')
    print('Verified reference contrasts, neuron labels, symmetry, zero diagonal, and probe order.')
    print(output.resolve())
