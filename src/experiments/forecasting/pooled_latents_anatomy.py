"""Session-matched population latent projections and recorded neuron anatomy."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def run(cfg):
    source = Path(cfg.pooled_trials)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    trials = pd.read_csv(source / 'coordinates.csv', dtype={'animal': str})
    features = np.load(source / 'cache/dynamic_latents.npy')
    anatomy = pd.read_csv(cfg.anatomy, dtype={'animal': str})
    fields = ['recording_id', 'animal', 'session', 'ap_mm', 'dv_mm', 'ml_mm']
    if not (anatomy.groupby('global_unit_id')[fields].nunique() == 1).all().all():
        raise ValueError('Anatomy differs across repeated trial-condition rows')
    units = anatomy.drop_duplicates('global_unit_id').copy()
    trials['session_date'] = trials.session.str[:10]
    if features.shape != (len(trials), 64) or not np.isfinite(features).all():
        raise ValueError('Invalid cached population latent matrix')
    if trials.trial_key.duplicated().any() or set(trials.recording_id) != set(units.recording_id):
        raise ValueError('Trial and anatomy cohorts do not match')
    if not np.isfinite(units[['ap_mm', 'dv_mm', 'ml_mm']]).all().all():
        raise ValueError('Missing atlas coordinates')

    # Match the raw latent representation used for UMAP; PCA applies global centering only.
    pca = PCA(n_components=2, svd_solver='full')
    scores = pca.fit_transform(features.astype(np.float64))
    trials[['pc1', 'pc2']] = scores
    sessions = sorted(trials.session_date.unique())
    if len(sessions) != 4:
        raise ValueError('This layout expects the four model recordings')
    colors = dict(zip(sessions, ['#0072B2', '#D55E00', '#009E73', '#CC79A7']))
    for coordinate in ['ap_mm', 'ml_mm']:
        display = 'display_' + coordinate
        units[display] = units[coordinate]
        # Spread only exact overlaps in each projection; never change DV or stored CCF.
        for _, group in units.groupby([coordinate, 'dv_mm']):
            if len(group) > 1:
                ordered = group.sort_values('global_unit_id').index
                units.loc[ordered, display] += np.linspace(
                    -cfg.duplicate_site_jitter_mm, cfg.duplicate_site_jitter_mm, len(group))
        assert (units[display] - units[coordinate]).abs().max() <= cfg.duplicate_site_jitter_mm + 1e-12

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.subplots_adjust(left=.075, right=.97, bottom=.12, top=.80, wspace=.23, hspace=.30)
    draw = trials.sample(frac=1, random_state=cfg.seed)
    for ax, x, y in [(axes[0, 0], 'umap_1', 'umap_2'), (axes[1, 0], 'pc1', 'pc2')]:
        ax.scatter(draw[x], draw[y], c=draw.session_date.map(colors), s=13,
                   alpha=.85, linewidths=.15, edgecolors='white')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set(title=f'A   Population-state UMAP · {len(trials):,} trials',
                   xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[], aspect='equal')
    axes[1, 0].set(title=f'C   Population-state PCA · {len(trials):,} trials',
                   xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',
                   ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')

    draw_units = units.sample(frac=1, random_state=cfg.seed)
    anatomy_width = max(4.2, *(units[c].max() - units[c].min() + .5 for c in ['ap_mm', 'ml_mm']))
    for ax, coordinate, title, label in [
        (axes[0, 1], 'ml_mm', 'B   Coronal projection', 'Medial–lateral'),
        (axes[1, 1], 'ap_mm', 'D   Sagittal projection', 'Anterior–posterior'),
    ]:
        ax.scatter(draw_units['display_' + coordinate], draw_units.dv_mm,
                   c=draw_units.session.map(colors), s=10, alpha=.8, linewidths=0)
        center = (units[coordinate].min() + units[coordinate].max()) / 2
        width = anatomy_width
        ax.set(title=f'{title} · {len(units):,} neurons',
               xlabel=f'{label} position · CCF (mm)',
               ylabel='Dorsal–ventral position · CCF (mm)',
               xlim=(center - width / 2, center + width / 2), ylim=(6.75, 2.8), aspect='equal')
        ax.text(.025, .97, 'DORSAL ↑', transform=ax.transAxes, va='top', fontsize=10, color='#344455')
        ax.text(.025, .03, 'VENTRAL ↓', transform=ax.transAxes, fontsize=10, color='#344455')
        ax.grid(alpha=.13)
        ax.spines[['top', 'right']].set_visible(False)
        assert ax.yaxis_inverted()

    handles = []
    for session in sessions:
        part = trials[trials.session_date.eq(session)]
        n_units = units.session.eq(session).sum()
        handles.append(Line2D([], [], marker='o', linestyle='', color=colors[session], markersize=7,
                             label=f'{session} · animal {part.animal.iloc[0]}\n'
                                   f'{len(part):,} trials · {n_units:,} neurons'))
    fig.suptitle('Population dynamics and recording locations', fontsize=21, y=.97)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .93),
               ncol=4, frameon=False, fontsize=10, columnspacing=2)
    fig.text(.075, .035,
             'Same four model recordings and session colors throughout; confirmed CP/ACB single- and multi-units.\n'
             'Left: one point per trial, combining −1 to 0 s and 0 to +1 s around the cue. Existing UMAP; PCA of raw 64D latents, globally centered.\n'
             'Right: one point per neuron. Coronal collapses AP; sagittal collapses ML. Projections, not individual atlas slices.\n'
             f'Exact overlaps spread horizontally by ≤{cfg.duplicate_site_jitter_mm * 1000:g} µm; DV unchanged.', fontsize=9, color='#454b52')
    fig.savefig(output / 'pooled_umap_pca_ccf.png', dpi=220, facecolor='white')
    plt.close(fig)
    trials[['trial_key', 'session_date', 'animal', 'umap_1', 'umap_2', 'pc1', 'pc2']].to_csv(
        output / 'trial_projections.csv', index=False)
    print(f'Saved {output / "pooled_umap_pca_ccf.png"}')
    print(f'{len(trials)} trials; {len(units)} unique neurons; PCA variance: '
          f'{pca.explained_variance_ratio_[0]:.3%}, {pca.explained_variance_ratio_[1]:.3%}')
