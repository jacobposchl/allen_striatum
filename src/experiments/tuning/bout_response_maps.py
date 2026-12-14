"""Response-space maps with and without retaining response magnitude."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from umap import UMAP

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.bout_onset_shape_psth import bout_baseline_rates
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def plot_maps(points, coordinates, variance, version, output):
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    categories = {
        'condition': [('left_reward', 'Left reward', '#db4c97'),
                      ('right_reward', 'Right reward', '#8054bd'),
                      ('left_omission', 'Left omission', '#ed8d22'),
                      ('right_omission', 'Right omission', '#139d7c')],
        'region': [('CP', 'CP', '#c99419'), ('ACB', 'ACB', '#334b62')],
        'cell_type': [('Unlabeled', 'Unlabeled', '#bdbdbd'),
                      ('D1', 'D1', '#7b3294'), ('D2', 'D2', '#008837')],
    }
    columns = ['condition', 'magnitude_hz', 'region', 'cell_type']
    titles = ['Choice × outcome', 'Response magnitude', 'Anatomical region', 'Cell type']
    magnitude = points.magnitude_hz.to_numpy()
    norm = LogNorm(vmin=magnitude.min(), vmax=magnitude.max())
    for row, method in enumerate(['PCA', 'UMAP']):
        xy = coordinates[method]
        for col, (column, title) in enumerate(zip(columns, titles)):
            ax = axes[row, col]
            if column == 'magnitude_hz':
                dots = ax.scatter(*xy.T, c=magnitude, cmap='viridis', norm=norm,
                                  s=19, alpha=.85, edgecolors='none')
                bar = fig.colorbar(dots, ax=ax, fraction=.045, pad=.025)
                bar.set_label('RMS ΔFR (Hz; log colors)', fontsize=9)
            else:
                for value, label, color in categories[column]:
                    selected = points[column].eq(value).to_numpy()
                    ax.scatter(*xy[selected].T, color=color, label=label,
                               s=19, alpha=.8, edgecolors='none')
                ax.legend(loc='upper right', fontsize=8, framealpha=.9,
                          ncol=2 if column == 'condition' else 1)
            if row == 0:
                ax.set_title(title, fontsize=14)
            if method == 'PCA':
                ax.set_xlabel(f'PC1 ({variance[0]:.1%})')
                ax.set_ylabel(f'PC2 ({variance[1]:.1%})')
            else:
                ax.set_xlabel('UMAP 1')
                ax.set_ylabel('UMAP 2')
                ax.set_xticks([])
                ax.set_yticks([])
            if col > 0:
                ax.set_ylabel('')
            ax.spines[['top', 'right']].set_visible(False)
    label = 'Baseline-subtracted firing rate' if version == 'raw' else 'Normalized baseline-subtracted response shape'
    fig.suptitle(f'December 10 · {label}', fontsize=21, y=.98)
    fig.text(.5, .93, f'One point = one neuron × trial category · {len(points)} responses · '
             f'{points.unit_id.nunique()} neurons', ha='center', fontsize=12)
    fig.subplots_adjust(left=.055, right=.97, top=.86, bottom=.07, wspace=.34, hspace=.29)
    path = output / f'{version}_pca_umap.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)


def load_responses(cfg):
    """Return metadata and raw/normalized curves for the shared response selection."""
    response_cfg = OmegaConf.load(resolve(cfg.response_config))
    source, cached_output = resolve(response_cfg.source), resolve(response_cfg.output)
    units = pd.read_csv(source / 'units.csv')
    with Recording(response_cfg.recording) as recording:
        metadata = recording.units.set_index('id').loc[units.id]
    np.testing.assert_allclose(units.drift_ptp, metadata.drift_ptp, equal_nan=True)
    ids = np.flatnonzero(np.isfinite(metadata.drift_ptp.to_numpy()))
    with np.load(cached_output / 'cache/bout_onset_trial_psth.npz') as cached:
        rates, edges = cached['mean_rate_hz'], cached['bin_edges_s']
    baseline = bout_baseline_rates(response_cfg, units, ids, edges, rates)
    delta = rates[:, ids] - baseline[:, ids, None]
    condition_indices, neuron_indices = np.where(np.isfinite(delta).all(axis=-1))
    curves = delta[condition_indices, neuron_indices]
    norms = np.linalg.norm(curves, axis=1)
    nonzero = norms > 1e-12
    print(f'{len(curves)} supported responses; {(~nonzero).sum()} zero-length curves excluded from both maps.', flush=True)
    curves, norms = curves[nonzero], norms[nonzero]
    condition_indices, neuron_indices = condition_indices[nonzero], neuron_indices[nonzero]
    selected_units = units.iloc[ids[neuron_indices]]
    points = pd.DataFrame(dict(unit_id=selected_units.id.to_numpy(),
                               condition=np.array(CONDITIONS)[condition_indices],
                               region=selected_units.ccf_acronym.to_numpy(),
                               cell_type=selected_units.label.to_numpy(),
                               baseline_hz=baseline[condition_indices, ids[neuron_indices]],
                               magnitude_hz=np.sqrt(np.mean(curves ** 2, axis=1))))
    assert not points.duplicated(['unit_id', 'condition']).any()
    assert set(points.region) <= {'CP', 'ACB'}
    assert set(points.cell_type) <= {'D1', 'D2', 'Unlabeled'}
    normalized = curves / norms[:, None]
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), 1)
    return points, curves, normalized


def run(cfg):
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    points, curves, normalized = load_responses(cfg)
    summaries = []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for version, features in [('raw', curves), ('normalized', normalized)]:
            print(f'Fitting {version} PCA and UMAP on {features.shape}', flush=True)
            pca = PCA(svd_solver='full')
            scores = pca.fit_transform(features)
            umap = UMAP(n_components=2, n_neighbors=int(cfg.n_neighbors),
                        min_dist=float(cfg.min_dist), metric='euclidean',
                        random_state=int(cfg.seed), n_jobs=1)
            coordinates = {'PCA': scores[:, :2], 'UMAP': umap.fit_transform(features)}
            table = points.copy()
            for method, xy in coordinates.items():
                assert np.isfinite(xy).all()
                table[f'{method.lower()}_1'] = xy[:, 0]
                table[f'{method.lower()}_2'] = xy[:, 1]
            table.to_csv(output / f'{version}_coordinates.csv', index=False)
            summaries.extend(dict(version=version, component=i + 1, explained_variance_ratio=v)
                             for i, v in enumerate(pca.explained_variance_ratio_))
            plot_maps(points, coordinates, pca.explained_variance_ratio_, version, output)
            print(f'{version}: first two PCs explain {pca.explained_variance_ratio_[:2].sum():.1%}', flush=True)
    pd.DataFrame(summaries).to_csv(output / 'pca_explained_variance.csv', index=False)
