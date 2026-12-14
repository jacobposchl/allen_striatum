"""Descriptive neuron-pair geometry using active-trial embedding centroids."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr


def summarize_bins(x, y, edges, minimum_pairs, group):
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        selected = (x >= left) & (x < right if right < edges[-1] else x <= right)
        if selected.sum() < minimum_pairs:
            continue
        rows.append(dict(group=group, distance_min_mm=left, distance_max_mm=right,
                         anatomical_distance_mm=np.median(x[selected]), pairs=selected.sum(),
                         embedding_q25=np.quantile(y[selected], .25),
                         embedding_median=np.median(y[selected]),
                         embedding_q75=np.quantile(y[selected], .75)))
    return pd.DataFrame(rows)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    (output / 'cache').mkdir(parents=True, exist_ok=True)
    anatomy = pd.read_csv(source / 'neuron_cluster_anatomy.csv', dtype={'animal': str})
    fields = ['recording_id', 'unit_id', 'session', 'animal', 'ap_mm', 'dv_mm', 'ml_mm']
    assert (anatomy.groupby('global_unit_id')[fields].nunique() == 1).all().all()
    anatomy = anatomy.drop_duplicates('global_unit_id')
    unit_tables, centroids = [], []
    for recording_id, units in anatomy.groupby('recording_id', sort=True):
        with np.load(source / 'cache' / recording_id / 'embeddings.npz') as data:
            units = units.set_index('unit_id').loc[data['unit_id']].reset_index()
            vectors = data['embedding'].astype(np.float64)
            spikes = data['cue_spikes']
        assert vectors.shape[:2] == spikes.shape
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=-1), 1, atol=2e-6)
        active = spikes > 0
        n_active = active.sum(0)
        keep = n_active > 0
        mean = np.einsum('tud,tu->ud', vectors, active) / np.maximum(n_active[:, None], 1)
        mean = mean[keep]
        norm = np.linalg.norm(mean, axis=1)
        if not np.isfinite(mean).all() or (norm < 1e-12).any():
            raise ValueError(f'Undefined embedding centroid: {recording_id}')
        units = units.loc[keep, fields + ['global_unit_id', 'region', 'cell_label', 'sorting']].copy()
        units['active_trials'] = n_active[keep]
        unit_tables.append(units)
        centroids.append(mean / norm[:, None])
    units = pd.concat(unit_tables, ignore_index=True)
    centroids = np.concatenate(centroids)
    coordinates = units[['ap_mm', 'dv_mm', 'ml_mm']].to_numpy()
    if not np.isfinite(coordinates).all():
        raise ValueError('Missing 3D CCF coordinates')
    pair_i, pair_j = np.triu_indices(len(units), 1)
    anatomical = pdist(coordinates, metric='euclidean')
    embedding = np.clip(pdist(centroids, metric='cosine'), 0, 2)
    session = units.session.to_numpy()
    within = session[pair_i] == session[pair_j]
    assert len(anatomical) == len(units) * (len(units) - 1) // 2
    # Check that condensed distances and pair identities use the same ordering.
    sample = np.linspace(0, len(pair_i) - 1, 100, dtype=int)
    np.testing.assert_allclose(anatomical[sample], np.linalg.norm(
        coordinates[pair_i[sample]] - coordinates[pair_j[sample]], axis=1))
    np.testing.assert_allclose(embedding[sample], 1 - np.sum(
        centroids[pair_i[sample]] * centroids[pair_j[sample]], axis=1), atol=1e-12)

    groups = {'All pairs': np.ones(len(pair_i), dtype=bool),
              'Within sessions': within, 'Across sessions': ~within}
    sessions = sorted(units.session.unique())
    for date in sessions:
        groups[date] = (session[pair_i] == date) & (session[pair_j] == date)
    edges = np.linspace(0, anatomical.max(), cfg.distance_bins + 1)
    summaries, binned = [], {}
    for name, mask in groups.items():
        x, y = anatomical[mask], embedding[mask]
        summaries.append(dict(group=name, pairs=len(x),
                              spearman_rho=spearmanr(x, y).statistic,
                              pearson_r=np.corrcoef(x, y)[0, 1],
                              median_anatomical_distance_mm=np.median(x),
                              median_embedding_distance=np.median(y)))
        binned[name] = summarize_bins(x, y, edges, cfg.minimum_pairs_per_bin, name)
    summary = pd.DataFrame(summaries).set_index('group')
    colors = dict(zip(sessions, ['#0072B2', '#D55E00', '#009E73', '#CC79A7']))
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.subplots_adjust(left=.08, right=.95, bottom=.17, top=.86, wspace=.30, hspace=.34)
    max_y = min(2, embedding.max() * 1.04)
    for ax, name, letter in zip(axes.flat, list(groups)[:3], 'ABC'):
        mask = groups[name]
        image = ax.hexbin(anatomical[mask], embedding[mask], gridsize=52, mincnt=1,
                          bins='log', cmap='viridis', linewidths=0,
                          extent=(0, anatomical.max(), 0, max_y))
        curve = binned[name]
        ax.fill_between(curve.anatomical_distance_mm, curve.embedding_q25, curve.embedding_q75,
                        color='#ee9340', alpha=.22)
        ax.plot(curve.anatomical_distance_mm, curve.embedding_median, color='#e87518', lw=2,
                label='Median; band = middle 50%')
        ax.set(title=f'{letter}   {name} · {mask.sum():,} neuron pairs\n'
                     f'Spearman ρ = {summary.loc[name, "spearman_rho"]:+.3f}',
               xlim=(0, anatomical.max() * 1.01), ylim=(0, max_y))
        ax.legend(loc='upper right', frameon=True, fontsize=8)
        fig.colorbar(image, ax=ax, fraction=.04, pad=.025, label='Pairs per hexagon (log scale)')
    ax = axes[1, 1]
    for date in sessions:
        curve = binned[date]
        ax.plot(curve.anatomical_distance_mm, curve.embedding_median,
                color=colors[date], marker='o', markersize=3, lw=1.7,
                label=f'{date} · ρ = {summary.loc[date, "spearman_rho"]:+.3f}')
    ax.set(title='D   Each session separately · binned medians',
           xlim=(0, anatomical[within].max() * 1.03), ylim=(0, max_y))
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    ax.grid(alpha=.15)
    for ax in axes.flat:
        ax.set(xlabel='3D CCF distance between neurons (mm)',
               ylabel='Learned-embedding cosine distance')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Do anatomically nearby neurons have similar learned embeddings?', fontsize=18, y=.97)
    fig.text(.5, .92, f'{len(units):,} CP/ACB neurons · four sessions · original 128D neuron embeddings',
             ha='center', fontsize=12, color='#536273')
    fig.text(.08, .04,
             'Each neuron: mean of unit-normalized cue-window embeddings across its nonzero-spike trials, then normalized again.\n'
             'Session-averaged geometry; trial conditions pooled. Five neurons with no active cue windows excluded.\n'
             'Anatomical distance uses raw AP, DV, ML atlas coordinates, including hemisphere differences; no display jitter.\n'
             'Pairs share neurons, so correlations are descriptive; no independent-pair p-values. Shading shows spread, not confidence intervals.',
             fontsize=9, color='#454b52')
    fig.savefig(output / 'embedding_vs_anatomical_distance.png', dpi=220, facecolor='white')
    plt.close(fig)
    summary.to_csv(output / 'distance_summary.csv')
    pd.concat(binned.values(), ignore_index=True).to_csv(output / 'distance_binned_trends.csv', index=False)
    units.to_csv(output / 'neurons.csv', index=False)
    np.savez_compressed(output / 'cache' / 'pairwise_distances.npz',
                        pair_i=pair_i.astype(np.int32), pair_j=pair_j.astype(np.int32),
                        ccf_distance_mm=anatomical, embedding_cosine_distance=embedding,
                        within_session=within, neuron_centroids=centroids)
    print(summary[['pairs', 'spearman_rho', 'pearson_r']].to_string(), flush=True)
    print(f'Saved {output / "embedding_vs_anatomical_distance.png"}', flush=True)
