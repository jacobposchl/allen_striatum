"""Display fixed transition groups in trial embeddings and sequence projections."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from .peak_timing_transitions import transition_codes, sequence_distance

COLORS = {1: '#0072b2', 2: '#d55e00', 3: '#8a49ad'}
CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']


def scatter_clusters(ax, frame, x, y, group=None, size=2):
    background = frame.loc[frame.cluster.eq(0) if group is None else ~frame.cluster.eq(group)]
    ax.scatter(background[x], background[y], c='#cdd0d4', s=size, alpha=.25, linewidths=0)
    selected = frame.loc[frame.cluster.gt(0) if group is None else frame.cluster.eq(group)]
    selected = selected.sample(frac=1, random_state=42)
    ax.scatter(selected[x], selected[y], c=selected.cluster.map(COLORS), s=size,
               alpha=.72, linewidths=0)
    ax.set(xticks=[], yticks=[])
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#bfc3c6')


def legend(fig, units, y):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', ls='', color=color,
                     label=f'C{group} · {(units.cluster == group).sum()} neurons', markersize=7)
               for group, color in COLORS.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, y),
               ncol=3, frameon=False, fontsize=12)


def sequence_projection(source, units, output):
    import matplotlib.pyplot as plt
    from umap import UMAP

    selected = units.loc[units.cluster.gt(0)].copy()
    arrays = []
    trial_ids = None
    for event in ['onset', 'offset']:
        frame = pd.read_csv(source / f'{event}_state_sequences.csv', index_col='unit_id').loc[selected.id]
        current_ids = frame.columns.astype(int).to_numpy()
        if trial_ids is not None:
            np.testing.assert_array_equal(trial_ids, current_ids)
        trial_ids = current_ids
        arrays.append(frame.replace({'B': 0, 'N': 1, 'A': 2, '?': -1}).to_numpy(dtype=np.int8))
    states = np.stack(arrays, axis=-1)
    codes = transition_codes(states, np.diff(trial_ids) == 1)
    cfg = OmegaConf.load(source / 'config.yaml')
    distance, _ = sequence_distance(codes, int(cfg.minimum_pair_overlap))
    # Each trial-pair/event is a categorical nine-way transition. Impute missing
    # entries with that trial-pair/event distribution, so missing is not a tenth state.
    flat = codes.reshape(len(selected), -1)
    flat = flat[:, (flat >= 0).any(axis=0)]
    valid = flat >= 0
    encoded = np.stack([flat == category for category in range(9)], axis=-1).astype(float)
    proportions = encoded.sum(axis=0) / valid.sum(axis=0)[:, None]
    encoded = np.where(valid[..., None], encoded, proportions[None])
    features = encoded.reshape(len(selected), -1)
    pca = PCA(n_components=2, svd_solver='full')
    pcs = pca.fit_transform(features)
    umap = UMAP(n_components=2, metric='precomputed', n_neighbors=15, min_dist=.1,
                random_state=42, n_jobs=1)
    xy = umap.fit_transform(distance)
    assert np.isfinite(pcs).all() and np.isfinite(xy).all()
    selected['pc1'], selected['pc2'] = pcs.T
    selected['umap_1'], selected['umap_2'] = xy.T
    selected.to_csv(output / 'sequence_projection_coordinates.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
    for ax, x, y, title in [(axes[0], 'pc1', 'pc2', 'PCA · Trial-aligned transition categories'),
                            (axes[1], 'umap_1', 'umap_2', 'UMAP · Original transition distances')]:
        scatter_clusters(ax, selected, x, y, size=45)
        ax.set_title(title, fontsize=13, pad=12)
        if x == 'pc1':
            ax.set_xlabel(f'PC1 · {pca.explained_variance_ratio_[0]:.1%} variance')
            ax.set_ylabel(f'PC2 · {pca.explained_variance_ratio_[1]:.1%} variance')
        else:
            ax.set(xlabel='UMAP 1', ylabel='UMAP 2')
    fig.suptitle('December 10 · Neuron transition sequences', fontsize=21, y=.98)
    legend(fig, units, .93)
    fig.subplots_adjust(left=.07, right=.98, top=.79, bottom=.17, wspace=.22)
    fig.text(.52, .065, 'One point = one neuron · Joint onset/offset sequences · Original cluster colors', ha='center', fontsize=12)
    fig.text(.52, .025, 'Clusters were defined from these sequences; separation here is not independent validation.', ha='center', fontsize=11, color='#555555')
    fig.savefig(output / 'sequence_pca_umap_clusters.png', dpi=200, facecolor='white')
    plt.close(fig)
    score = silhouette_score(distance, selected.cluster, metric='precomputed')
    print(f'Original-distance silhouette: {score:.4f}; sequence PCA variance: {pca.explained_variance_ratio_}')
    return pca.explained_variance_ratio_, score


def run(source, embeddings, pooled, output=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    source, embeddings, pooled = Path(source), Path(embeddings), Path(pooled)
    output = Path(output) if output else source / 'embedding_views'
    output.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(source / 'neuron_clusters.csv')
    assignment = units.set_index('id').cluster
    frame = pd.read_csv(pooled / 'pooled_coordinates_and_peak_colors.csv')
    condition_frame = pd.read_csv(embeddings / 'trial_neuron_umap_coordinates.csv')
    pooled_cfg = OmegaConf.load(pooled / 'config.yaml')
    if Path(pooled_cfg.source).resolve() != embeddings.resolve():
        raise ValueError('Pooled coordinates come from a different embedding source.')
    for data in [frame, condition_frame]:
        if data.duplicated(['unit_id', 'stored_trial_index']).any():
            raise ValueError('Duplicate neuron-trial points.')
        if not data.unit_id.isin(assignment.index).all():
            raise ValueError('Embedding neuron absent from the cluster cohort.')
        data['cluster'] = data.unit_id.map(assignment)
        assert np.isfinite(data[['umap_1', 'umap_2']]).all().all()
    if set(map(tuple, frame[['unit_id', 'stored_trial_index']].to_numpy())) != set(map(tuple, condition_frame[['unit_id', 'stored_trial_index']].to_numpy())):
        raise ValueError('Pooled and condition-wise UMAP selections differ.')
    variance = pd.read_csv(pooled / 'pca_explained_variance.csv').explained_variance_ratio.to_numpy()
    coverage = units[['id', 'cluster']].copy()
    coverage['embedding_points'] = coverage.id.map(frame.unit_id.value_counts()).fillna(0).astype(int)
    coverage.to_csv(output / 'embedding_coverage.csv', index=False)
    print(f'Embeddings: {len(frame):,} neuron-trial points; {frame.unit_id.nunique()} neurons; '
          f'{((coverage.cluster > 0) & (coverage.embedding_points == 0)).sum()} clustered neurons missing.')
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    for row, (x, y, name) in enumerate([('pc1', 'pc2', 'PCA'), ('umap_1', 'umap_2', 'UMAP')]):
        for col, group in enumerate([None, 1, 2, 3]):
            ax = axes[row, col]
            scatter_clusters(ax, frame, x, y, group, size=2.2)
            if row == 0:
                ax.set_title('All three clusters' if group is None else f'Cluster {group}', fontsize=14)
            if col == 0:
                ax.set_ylabel(f'{name}\n' + (f'PC2 · {variance[1]:.1%}' if name == 'PCA' else 'UMAP 2'), fontsize=12)
            ax.set_xlabel(f'PC1 · {variance[0]:.1%}' if name == 'PCA' else 'UMAP 1', fontsize=11)
    fig.suptitle('December 10 · Trial-varying NuCLR embeddings', fontsize=23, y=.98)
    legend(fig, units, .935)
    fig.subplots_adjust(left=.065, right=.985, top=.83, bottom=.125, wspace=.13, hspace=.22)
    fig.text(.52, .063, f'{len(frame):,} neuron × trial points · All trial types pooled · Identical coordinates across each row', ha='center', fontsize=12)
    fig.text(.52, .025, 'Color = fixed neuron cluster · Gray = unassigned neurons or other clusters · Cue windows: −0.5 to +3 s · No trial pooling per neuron', ha='center', fontsize=11, color='#555555')
    fig.savefig(output / 'nuclr_pooled_pca_umap_clusters.png', dpi=200, facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for ax, condition in zip(axes.flat, CONDITIONS):
        part = condition_frame.loc[condition_frame.condition.eq(condition)]
        scatter_clusters(ax, part, 'umap_1', 'umap_2', size=3)
        ax.set_title(condition.replace('_', ' · ').title(), fontsize=15)
    fig.suptitle('December 10 · NuCLR UMAP by choice and outcome', fontsize=21, y=.975)
    legend(fig, units, .933)
    fig.subplots_adjust(left=.06, right=.98, top=.85, bottom=.09, hspace=.18, wspace=.12)
    fig.text(.52, .028, 'One point = neuron × trial · Each panel has its own saved UMAP fit; axes do not align between panels.', ha='center', fontsize=10)
    fig.savefig(output / 'nuclr_condition_umap_clusters.png', dpi=200, facecolor='white')
    plt.close(fig)
    sequence_variance, silhouette = sequence_projection(source, units, output)
    (output / 'methods.txt').write_text(
        f'Fixed original cluster assignments: {source}/neuron_clusters.csv. No reclustering. '
        f'NuCLR coordinates reused unchanged from {pooled} and {embeddings}; exact neuron/trial '
        'point sets checked. Unit IDs map colors; no averaging across trials or neurons. '
        'All 145 clustered neurons are represented; unassigned neurons shown gray. Original '
        'active-window selection excludes zero-spike windows and some trials. Cluster labels '
        'are not inputs to any projection. Colors are consistent across all new figures.\n'
        'Sequence PCA: concatenate directed transition categories at original consecutive trial '
        'pairs, for onset and offset. Nine one-hot categories per pair/event; gaps excluded. '
        'Undefined entries imputed using observed category proportions across neurons at the '
        'same pair/event, not treated as a biological state. Centered full-SVD PCA without '
        f'z-scoring; two variance fractions {sequence_variance.tolist()}. Imputation can affect geometry.\n'
        'Sequence UMAP: original equal-event pairwise transition mismatch distances with jointly '
        'defined entries and original minimum-overlap threshold. 15 neighbors, min_dist=0.1, '
        f'seed=42, precomputed distance. Original-space silhouette={silhouette:.6f}. '
        'Missingness and coverage still affect pairwise support. Sequence projections are '
        'descriptive, not independent evidence of discrete biological classes. Neither pooled '
        'embedding overlap nor 2D separation establishes high-dimensional predictive performance.\n')
    print(output)
