"""Average the retained unit-by-trial embeddings before fitting a neuron UMAP."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from umap import UMAP


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    points = pd.read_csv(cfg.points)
    units = pd.read_csv(source / 'units.csv')
    trials = pd.read_csv(source / 'trials.csv')
    if points.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Expected one retained point per neuron and trial')
    if not points.region.isin(['CP', 'ACB']).all() or not points.cue_window_spike_count.gt(0).all():
        raise ValueError('Expected CP/ACB points with zero-spike windows excluded')
    if not 2 <= cfg.neighbors < points.unit_id.nunique() or not 0 <= cfg.min_dist <= 1:
        raise ValueError('Invalid UMAP neighbor count or minimum distance')
    unit_rows = pd.Series(np.arange(len(units)), index=units.id).loc[points.unit_id].to_numpy()
    trial_rows = pd.Series(np.arange(len(trials)), index=trials.stored_trial_index).loc[points.stored_trial_index].to_numpy()
    np.testing.assert_array_equal(units.ccf_acronym.to_numpy()[unit_rows], points.region)
    np.testing.assert_allclose(trials.goCue_start_time.to_numpy()[trial_rows], points.cue_time_s)
    with np.load(source / 'cache/trained_full.npz') as cache:
        np.testing.assert_array_equal(cache['unit_indices'], np.arange(len(units)))
        vectors = cache['embedding'][trial_rows, :, unit_rows].astype(np.float64)
    # Reproduce the vectors used for the trial-level UMAP and region readout.
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError('Invalid trial embeddings')
    vectors /= norms
    vectors = vectors.mean(axis=1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError('Zero-length cue-averaged embedding')
    vectors /= norms

    retained_units, inverse, counts = np.unique(unit_rows, return_inverse=True, return_counts=True)
    averages = np.zeros((len(retained_units), vectors.shape[1]), dtype=np.float64)
    np.add.at(averages, inverse, vectors)
    averages /= counts[:, None]
    for i in range(len(retained_units)):
        np.testing.assert_allclose(averages[i], vectors[inverse == i].mean(axis=0), atol=1e-12)
    norms = np.linalg.norm(averages, axis=1, keepdims=True)
    if not np.isfinite(averages).all() or (norms == 0).any():
        raise ValueError('Invalid neuron-averaged embedding')
    averages /= norms
    print(f'Pooling {len(points):,} retained trial points into {len(averages)} neurons; fitting UMAP.', flush=True)
    coordinates = UMAP(n_neighbors=cfg.neighbors, min_dist=cfg.min_dist, metric='cosine',
                       random_state=cfg.seed, n_jobs=1).fit_transform(averages)
    if coordinates.shape != (len(retained_units), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid UMAP output')
    frame = pd.DataFrame({'unit_id': units.id.to_numpy()[retained_units],
                          'region': units.ccf_acronym.to_numpy()[retained_units],
                          'trials_averaged': counts, 'umap_1': coordinates[:, 0], 'umap_2': coordinates[:, 1]})
    condition_counts = pd.crosstab(points.unit_id, points.condition).add_prefix('trials_')
    frame = frame.join(condition_counts, on='unit_id')
    assert frame.unit_id.is_unique and frame.trials_averaged.sum() == len(points)
    np.testing.assert_array_equal(frame[condition_counts.columns].sum(axis=1), frame.trials_averaged)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'neuron_umap_coordinates.csv', index=False)
    # The pooled vectors support subsequent neuron-level region decoding.
    np.savez_compressed(output / 'neuron_embeddings.npz', unit_id=frame.unit_id.to_numpy(), embedding=averages)
    OmegaConf.save(cfg, output / 'config.yaml')

    palette = {'CP': '#c99419', 'ACB': '#334b62'}
    part = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(part.umap_1, part.umap_2, c=part.region.map(palette), s=43,
               alpha=.9, edgecolors='white', linewidths=.45)
    ax.legend(handles=[Line2D([], [], marker='o', linestyle='', color=color, markersize=8,
                             label=f'{region} · {frame.region.eq(region).sum()} neurons')
                       for region, color in palette.items()], loc='best', frameon=False)
    ax.set(title=f'Trial-averaged neuron embeddings\nOne dot per neuron · {len(frame)} neurons',
           xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.text(.08, .025, 'December 10 · CP gold, ACB blue. All four trial conditions pooled.\n'
             'Original 128D vectors averaged across retained trials per neuron, then UMAP refit.\n'
             'Equal weight per trial; existing zero-spike and point-selection filters retained.', fontsize=10)
    fig.savefig(output / 'neuron_umap_by_region.png', dpi=180, facecolor='white')
    plt.close(fig)
    print(frame.groupby('region').agg(neurons=('unit_id', 'size'), trial_points=('trials_averaged', 'sum')).to_string(), flush=True)
    print(f'Saved {output / "neuron_umap_by_region.png"}', flush=True)
