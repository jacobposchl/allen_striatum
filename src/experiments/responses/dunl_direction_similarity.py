"""Sign-invariant similarities of unit response axes, with optional spread agreement."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters


def similarities(axes, spread):
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    angular = np.clip(axes @ axes.T, -1, 1)**2
    agreement = 2 * np.outer(spread, spread) / (spread[:, None]**2 + spread[None, :]**2)
    return angular, angular * agreement


def run(source, output):
    require_compute()
    source, output = resolve(source), resolve(output)
    cfg = OmegaConf.load(source / 'config.yaml')
    if OmegaConf.to_container(cfg.unit_filters) != load_unit_filters():
        raise ValueError('Source axes use different unit eligibility')
    embedding_cfg = OmegaConf.load(resolve(cfg.source) / 'config.yaml')
    if OmegaConf.to_container(embedding_cfg.unit_filters) != load_unit_filters():
        raise ValueError('Source projection uses different unit eligibility')
    units = pd.read_csv(source / 'neuron_axes.csv')
    if not units.unit_index.is_unique:
        raise ValueError('Duplicated unit identities')
    units['centered_angle_deg'] = (units.axis_angle_deg + 90) % 180 - 90
    units = units.sort_values(['centered_angle_deg', 'unit_index']).reset_index(drop=True)
    units.insert(0, 'matrix_rank', np.arange(1, len(units) + 1))
    axes = units[['axis_x', 'axis_y']].to_numpy()
    spread = units.axis_sd.to_numpy()
    if not np.isfinite(axes).all() or not np.isfinite(spread).all() or (spread <= 0).any():
        raise ValueError('Axes and spread must be finite, with positive spread')
    angular, combined = similarities(axes, spread)
    for matrix in (angular, combined):
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(matrix), 1, atol=1e-12)
    output.mkdir(parents=True, exist_ok=True)
    units.to_csv(output / 'neuron_matrix_order.csv', index=False)
    np.savez_compressed(output / 'similarity_matrices.npz', unit_index=units.unit_index.to_numpy(),
                        angular_similarity=angular.astype(np.float32),
                        direction_spread_similarity=combined.astype(np.float32))
    OmegaConf.save(OmegaConf.create(dict(
        source=str(source), unit_filters=load_unit_filters(), units=len(units),
        source_fingerprint=embedding_cfg.resolved.source_fingerprint,
        ordering='Ascending axial angle in [-90, 90) degrees; horizontal at zero',
        angular_similarity='cos(angle_i - angle_j)^2; opposite axis signs are equivalent',
        magnitude='Standard deviation of trial coordinates along the first within-unit principal axis, in UMAP units',
        combined_similarity='angular_similarity * 2*sd_i*sd_j/(sd_i^2+sd_j^2)',
        heldout_capture='Existing mean across 20 half-trial splits in the fixed embedding',
        interpretation='Descriptive pairwise geometry; sorting induces bands, not a cluster test; low-capture axes may be poorly determined',
    )), output / 'config.yaml')
    draw(units, angular, combined, output)
    off_diagonal = np.triu_indices(len(units), 1)
    print(f'{len(units)} units; axis spread {spread.min():.2f}–{spread.max():.2f} UMAP units.')
    print(f'Median pairwise angular similarity: {np.median(angular[off_diagonal]):.3f}')
    print(f'Median direction/spread similarity: {np.median(combined[off_diagonal]):.3f}')
    print(output / 'neuron_direction_similarity.png')


def draw(units, angular, combined, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, panels = plt.subplots(2, 2, figsize=(11.2, 7.5), layout='constrained',
                               gridspec_kw={'height_ratios': [4.2, 1.15]})
    angles = units.centered_angle_deg.to_numpy()
    tick_positions = np.array([np.argmin(np.abs(angles - value)) for value in [-90, -45, 0, 45, 90]])
    tick_labels = [f'{int(round(angles[position]))}°' for position in tick_positions]
    for ax, matrix, title in zip(panels[0], [angular, combined],
                                  ['Direction similarity', 'Direction + spread similarity']):
        heatmap = ax.imshow(matrix, origin='lower', cmap='viridis', vmin=0, vmax=1,
                            interpolation='nearest', rasterized=True)
        ax.set(title=f'{title} · {len(units)} units', xlabel='Units ordered by axis angle',
               ylabel='Units ordered by axis angle', xticks=tick_positions, yticks=tick_positions,
               xticklabels=tick_labels, yticklabels=tick_labels)
        fig.colorbar(heatmap, ax=ax, fraction=.046, pad=.025, ticks=[0, .25, .5, .75, 1], label='Similarity')
        for spine in ax.spines.values():
            spine.set_visible(False)
    positions = np.arange(len(units))
    panels[1, 0].scatter(positions, units.axis_sd, s=7, color='#527e99', alpha=.6, linewidths=0)
    panels[1, 0].set(title='Magnitude: trial spread along the axis', ylabel='SD (UMAP units)', ylim=(0, None))
    panels[1, 1].scatter(positions, 100 * units.heldout_axis_capture, s=7, color='#8262a3', alpha=.6, linewidths=0)
    panels[1, 1].axhline(50, color='.5', lw=.8, ls=':')
    panels[1, 1].set(title='How much other-trial variation the axis captures', ylabel='Held-out variance (%)', ylim=(0, 100))
    for ax in panels[1]:
        ax.set(xlim=(-.5, len(units) - .5), xticks=tick_positions, xticklabels=tick_labels,
               xlabel='Units in the same angle order')
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    fig.savefig(output / 'neuron_direction_similarity.png', dpi=200)
    plt.close(fig)
