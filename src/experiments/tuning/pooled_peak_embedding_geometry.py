"""Compare pooled PCA and saved joint UMAP with bout-relative peak timing colors."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA


def run(cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    source, peaks, output = Path(cfg.source), Path(cfg.peak_source), Path(cfg.output)
    source_cfg = OmegaConf.load(source / 'config.yaml')
    joint_cfg = OmegaConf.load(source / 'joint_conditions/config.yaml')
    cache_cfg = OmegaConf.load(source / 'cache/config.yaml')
    for field in ['checkpoint_identity', 'input_counts_sha256']:
        if source_cfg[field] != joint_cfg[field] or source_cfg[field] != cache_cfg[field]:
            raise ValueError(f'Pooled UMAP and embedding cache differ: {field}')
    peak_cfg = OmegaConf.load(peaks / 'config.yaml')
    if Path(peak_cfg.source).resolve() != source.resolve():
        raise ValueError('Peak colors were mapped to a different embedding source')
    frame = pd.read_csv(source / 'joint_conditions/trial_condition_umap_coordinates.csv')
    colors = pd.read_csv(peaks / 'neuron_trial_peak_colors.csv')
    keys = ['unit_id', 'stored_trial_index']
    if set(map(tuple, frame[keys].to_numpy())) != set(map(tuple, colors[keys].to_numpy())):
        raise ValueError('Joint UMAP and peak-colored UMAP must contain exactly the same points')
    original_xy = frame[['umap_1', 'umap_2']].to_numpy(copy=True)
    selected_columns = keys + ['condition', 'cue_time_s', 'cue_window_spike_count',
                               'condition_trial', 'onset_peak_s', 'offset_peak_s',
                               'onset_boundary_peak', 'offset_boundary_peak']
    frame = frame.merge(colors[selected_columns], on=keys, how='left',
                        validate='one_to_one', suffixes=('', '_checked'), sort=False)
    for field in ['condition', 'cue_time_s', 'cue_window_spike_count']:
        np.testing.assert_array_equal(frame[field], frame[field + '_checked'])
        frame = frame.drop(columns=field + '_checked')
    np.testing.assert_array_equal(frame[['umap_1', 'umap_2']], original_xy)
    with np.load(source / 'cache/cue_embeddings.npz') as cache:
        unit_index = pd.Index(cache['unit_id']).get_indexer(frame.unit_id)
        trial_index = pd.Index(cache['stored_trial_index']).get_indexer(frame.stored_trial_index)
        if (unit_index < 0).any() or (trial_index < 0).any():
            raise ValueError('Point identity missing from embedding cache')
        np.testing.assert_array_equal(cache['phase_counts'][trial_index, unit_index].sum(-1),
                                      frame.cue_window_spike_count)
        vectors = cache['embedding'][trial_index, unit_index].astype(np.float64)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (lengths <= 0).any() or not frame.cue_window_spike_count.gt(0).all():
        raise ValueError('Invalid active-trial embedding')
    # Match the unit-length input vectors used by the saved cosine UMAP.
    vectors /= lengths
    pca = PCA(n_components=2, svd_solver='full')
    coordinates = pca.fit_transform(vectors)
    if not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite PCA projection')
    np.testing.assert_allclose(coordinates.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(pca.components_ @ pca.components_.T, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(coordinates.var(0, ddof=1), pca.explained_variance_, rtol=1e-10)
    frame['pc1'], frame['pc2'] = coordinates.T
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'pooled_coordinates_and_peak_colors.csv', index=False)
    variance = pd.DataFrame({'component': ['PC1', 'PC2'],
                             'explained_variance_ratio': pca.explained_variance_ratio_,
                             'cumulative_variance_ratio': np.cumsum(pca.explained_variance_ratio_)})
    variance.to_csv(output / 'pca_explained_variance.csv', index=False)
    pd.DataFrame({'dimension': np.arange(vectors.shape[1]), 'mean': pca.mean_,
                  'pc1_loading': pca.components_[0], 'pc2_loading': pca.components_[1]}).to_csv(
                      output / 'pca_loadings.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    part = frame.sample(frac=1, random_state=int(cfg.seed))
    norm = Normalize(-.5, .5)
    cmap = matplotlib.colormaps[str(cfg.colormap)]
    fig, axes = plt.subplots(2, 2, figsize=tuple(cfg.figure_size))
    fig.subplots_adjust(left=.075, right=.975, top=.81, bottom=.115, wspace=.20, hspace=.22)
    for row, event in enumerate(['onset', 'offset']):
        for column, (x, y, name) in enumerate([('pc1', 'pc2', 'PCA'), ('umap_1', 'umap_2', 'UMAP')]):
            ax = axes[row, column]
            valid = part[f'{event}_peak_s'].notna()
            ax.scatter(part.loc[~valid, x], part.loc[~valid, y], c='#bdbdbd',
                       s=float(cfg.point_size), alpha=.3, linewidths=0)
            ax.scatter(part.loc[valid, x], part.loc[valid, y], c=part.loc[valid, f'{event}_peak_s'],
                       s=float(cfg.point_size), cmap=cmap, norm=norm, alpha=.85, linewidths=0)
            ax.set_title(f'{name} · Peak relative to bout {event}', fontsize=15, pad=10)
            ax.spines[['top', 'right']].set_visible(False)
            if name == 'PCA':
                ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=11)
                ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=11)
            else:
                ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
            ax.text(.02, .98, f'{valid.mean():.1%} defined peaks', transform=ax.transAxes,
                    va='top', fontsize=9, color='#555')
    for column in range(2):
        np.testing.assert_allclose(axes[0, column].get_xlim(), axes[1, column].get_xlim())
        np.testing.assert_allclose(axes[0, column].get_ylim(), axes[1, column].get_ylim())
    fig.suptitle('December 10 · All trial types pooled', fontsize=22, y=.975)
    fig.text(.5, .933, f'{len(frame):,} individual neuron–trial embeddings · No averaging across trials or neurons',
             ha='center', fontsize=12)
    bar_ax = fig.add_axes([.26, .878, .50, .019])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar_ax, orientation='horizontal')
    bar.set_ticks([-.5, -.25, 0, .25, .5])
    bar.set_label('Peak firing time relative to bout event (s) · blue: before · red: after', fontsize=11)
    fig.text(.075, .036,
             'One point = neuron × trial. Colors retain the same five-trial, within-condition peak estimates; gray = undefined peak.\n'
             'PCA uses centered, unit-length 128D embeddings. UMAP reuses the saved joint fit across all four conditions.',
             fontsize=10, linespacing=1.6)
    path = output / 'pooled_pca_umap_peak_timing.png'
    fig.savefig(path, dpi=int(cfg.dpi), facecolor='white'); plt.close(fig)
    (output / 'methods.txt').write_text(
        f'Source: {source}\nPeak labels: {peaks}/neuron_trial_peak_colors.csv\n'
        'Pool the four choice/outcome groups into one point cloud; retain every original active '
        'neuron-trial point without averaging, balancing conditions, or downsampling. Thus conditions '
        'with more retained points carry more weight. Pooled UMAP is the existing joint_conditions '
        'fit, not a concatenation of independently fitted condition UMAPs. Verify checkpoint and input '
        'hashes and exact point-set identity; join peak colors by neuron ID and stored trial ID and '
        'check condition, cue time and spike counts.\n'
        'PCA is fit once across all pooled 128D pre-projector embedding vectors after unit L2 '
        'normalization, matching the input normalization of the saved cosine UMAP. PCA centers '
        'features; no per-dimension z-scoring or whitening. Use full SVD and retain PC1/PC2. '
        'Both event rows use identical points and coordinates in identical shuffled drawing order.\n'
        'Colors are exactly the prior five-trial within-condition bout peak latencies, not recomputed '
        'using mixed trial types. Peak search is -0.5 to +0.5 seconds with 100-ms bins and Gaussian '
        'sigma 100 ms; boundary maxima are retained and undefined peaks are gray. Embeddings are '
        'cue-aligned -0.5 to +3 seconds, rather than bout-aligned. See the peak-source methods for '
        'edge-window support and tied-peak treatment. No new statistical association test is performed.\n')
    print(variance.to_string(index=False))
    print(f'{len(frame):,} points; {frame.unit_id.nunique()} neurons; {frame.stored_trial_index.nunique()} trials')
    print(f'Saved {path}')
