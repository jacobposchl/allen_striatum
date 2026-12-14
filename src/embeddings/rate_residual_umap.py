"""Remove linear log-rate effects from saved embeddings and refit UMAP."""
from pathlib import Path

import numpy as np
import pandas as pd


def run(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from umap import UMAP

    folder = Path(folder)
    frame = pd.read_csv(folder / 'umap_coordinates_excluding_2025-04-08.csv')
    metadata = pd.read_csv(folder / 'unit_metadata.csv')
    keys = ['recording_id', 'source_unit_row']
    source = pd.MultiIndex.from_frame(metadata[keys])
    target = pd.MultiIndex.from_frame(frame[keys])
    if not source.is_unique or not target.is_unique:
        raise ValueError('Neuron identities must be unique')
    rows = source.get_indexer(target)
    if (rows < 0).any():
        raise ValueError('Some selected neurons have no saved embedding')
    with np.load(folder / 'neuron_embeddings.npz') as saved:
        values = saved['trained'][rows].astype(np.float64)
    rate = frame.sampled_firing_rate_hz.to_numpy(float)
    if not np.isfinite(values).all() or not np.isfinite(rate).all() or (rate <= 0).any():
        raise ValueError('Finite embeddings and positive firing rates are required')
    log_rate = np.log10(rate)
    design = np.column_stack([np.ones(len(frame)), log_rate])
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != 2:
        raise ValueError('Firing rate does not vary across neurons')
    residuals = values - design @ coefficients
    if not np.isfinite(residuals).all() or (np.linalg.norm(residuals, axis=1) < 1e-10).any():
        raise ValueError('Residual embeddings are unsuitable for cosine UMAP')
    if not np.allclose(design.T @ residuals, 0, atol=1e-8):
        raise ValueError('Residual embeddings are not orthogonal to the rate covariate')
    centered = values-values.mean(axis=0)
    removed = 1-np.square(residuals).sum()/np.square(centered).sum()
    output = folder / 'log_rate_regressed'
    output.mkdir(exist_ok=True)
    xy = UMAP(n_neighbors=15, min_dist=.1, metric='cosine', random_state=0,
              n_jobs=1).fit_transform(residuals)
    frame[['residual_umap_1', 'residual_umap_2']] = xy
    frame.to_csv(output / 'unit_coordinates.csv', index=False)
    np.savez_compressed(output / 'regression.npz', residual_embeddings=residuals,
                        coefficients=coefficients, design_columns=np.array(['intercept', 'log10_rate_hz']),
                        centered_variance_removed_fraction=removed)
    colors = {'D1': '#2378B5', 'D2': '#E58928', 'Unlabeled': '#C8CDD3'}
    labels = frame.label.to_numpy()
    untagged = labels == 'Unlabeled'
    tagged = np.random.default_rng(0).permutation(np.flatnonzero(~untagged))
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(*xy[untagged].T, s=16, color=colors['Unlabeled'], alpha=.65, linewidths=0)
    ax.scatter(*xy[tagged].T, c=[colors[v] for v in labels[tagged]], s=32,
               alpha=.95, edgecolors='white', linewidths=.3)
    handles = [Line2D([], [], marker='o', linestyle='', color=colors[v], markersize=7,
                      label=f'{"Untagged" if v == "Unlabeled" else v} (n = {(labels == v).sum():,})')
               for v in ['D1', 'D2', 'Unlabeled']]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=10)
    ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('nuCLR after regressing out log firing rate', fontsize=18, weight='bold', y=.97)
    fig.text(.5, .925, f'{len(frame):,} CP/ACB units · April 8 excluded · D1 / D2 / untagged', ha='center', fontsize=12)
    fig.text(.08, .035, 'OLS per embedding dimension: intercept + log₁₀(mean firing rate). UMAP refitted on residuals.\nCosine metric · 15 neighbors · min_dist = 0.1 · seed = 0. Linear log-rate effects removed; nonlinear effects may remain.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.08, right=.78, top=.88, bottom=.13)
    fig.savefig(output / 'cell_types_umap.png', dpi=180, facecolor='white')
    plt.close(fig)
    print(f'Units: {len(frame)}; centered embedding variance removed: {removed:.2%}', flush=True)
    print(f'Max absolute residual/design inner product: {np.abs(design.T @ residuals).max():.3g}', flush=True)
    print(f'Plot: {output / "cell_types_umap.png"}', flush=True)


def plot_annotations(folder):
    """Recolor an existing residual UMAP without changing any coordinates."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    output = Path(folder) / 'log_rate_regressed'
    frame = pd.read_csv(output / 'unit_coordinates.csv', dtype={'animal': str})
    xy = frame[['residual_umap_1', 'residual_umap_2']].to_numpy()
    fields = ['sampled_firing_rate_hz', 'ccf_ap', 'ccf_dv', 'ccf_ml']
    if not np.isfinite(xy).all() or not np.isfinite(frame[fields].to_numpy()).all():
        raise ValueError('UMAP coordinates and continuous annotations must be finite')
    order = np.random.default_rng(0).permutation(len(frame))
    animal_colors = dict(zip(sorted(frame.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E']))
    session_colors = dict(zip(frame.session_label.drop_duplicates(), plt.get_cmap('tab20').colors))
    fig, axes = plt.subplots(2, 3, figsize=(22, 12))
    fig.subplots_adjust(left=.045, right=.84, top=.87, bottom=.10, wspace=.42, hspace=.25)
    for ax, field, title in [(axes[0, 0], 'sampled_firing_rate_hz', 'Firing rate'),
                             (axes[1, 0], 'ccf_ap', 'Anterior–posterior (AP)'),
                             (axes[1, 1], 'ccf_dv', 'Dorsal–ventral (DV)'),
                             (axes[1, 2], 'ccf_ml', 'Medial–lateral (ML)')]:
        values = frame[field].to_numpy()
        norm = LogNorm(values.min(), values.max()) if field == 'sampled_firing_rate_hz' else None
        dots = ax.scatter(*xy[order].T, c=values[order], norm=norm, cmap='viridis',
                          s=13, alpha=.9, linewidths=0)
        bar = fig.colorbar(dots, ax=ax, fraction=.045, pad=.025)
        if norm is not None:
            bar.set_label('Mean firing rate (Hz; log scale)')
            ticks = [v for v in [2, 5, 10, 20, 50] if values.min() <= v <= values.max()]
            bar.set_ticks(ticks, labels=[str(v) for v in ticks])
            bar.minorticks_off()
        else:
            bar.set_label('CCF coordinate (µm)')
        ax.set_title(title, loc='left', fontsize=14, weight='bold')
    for ax, field, palette, title in [(axes[0, 1], 'animal', animal_colors, 'Animal'),
                                       (axes[0, 2], 'session_label', session_colors, 'Session')]:
        values = frame[field].to_numpy()
        ax.scatter(*xy[order].T, c=[palette[v] for v in values[order]], s=13, alpha=.85, linewidths=0)
        handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5, label=str(label))
                   for label, color in palette.items()]
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
        ax.set_title(title, loc='left', fontsize=14, weight='bold')
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Rate-regressed nuCLR UMAP · firing rate, identity and anatomy', fontsize=22, weight='bold', y=.97)
    fig.text(.5, .925, f'{len(frame):,} CP/ACB neurons · April 8 excluded · identical saved coordinates in all six panels',
             ha='center', fontsize=13)
    fig.text(.045, .035, 'Each embedding dimension was regressed on intercept + log₁₀(mean firing rate). Only linear log-rate effects were removed.\n'
             'Rate is measured over sampled behavior windows. CCF coordinates retain both hemispheres without mirroring. No UMAP refitting in these views.',
             fontsize=11, color='#526171')
    path = output / 'firing_rate_animal_session_ccf_umap.png'
    fig.savefig(path, dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f'Plot: {path}', flush=True)
