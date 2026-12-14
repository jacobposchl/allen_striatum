"""Matching metadata overlays on pooled neuron-level UMAP or PCA coordinates."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.lines import Line2D

from src.data.io import resolve


def plot_pca_regions(cfg):
    """Overlay known anatomy on the saved PCA without refitting or assigning labels."""
    from src.embeddings.recording_regions import region_palette
    output = resolve(cfg.output)
    frame = pd.read_csv(output / 'pooled_pca_coordinates.csv')
    variance = pd.read_csv(output / 'explained_variance.csv').explained_variance_ratio
    if frame.global_unit_id.duplicated().any() or not np.isfinite(frame[['pc_1', 'pc_2']]).all().all():
        raise ValueError('Expected unique units and finite saved PCA coordinates')
    palette = region_palette(frame)
    points = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))].copy()
    points['region_group'] = points.region.where(points.region.isin(['CP', 'ACB', 'Region unavailable']), 'Other labeled regions')
    grouped_palette = {'CP': palette['CP'], 'ACB': palette['ACB'],
                       'Other labeled regions': '#67977b', 'Region unavailable': palette['Region unavailable']}
    fig, axes = plt.subplots(1, 2, figsize=(21, 10), layout='constrained')
    for ax, field, colors, title in zip(axes, ['region', 'region_group'], [palette, grouped_palette],
                                       ['Recorded brain region', 'CP and ACB relative to other regions']):
        unknown = points.region.eq('Region unavailable')
        ax.scatter(points.loc[unknown, 'pc_1'], points.loc[unknown, 'pc_2'],
                   c=palette['Region unavailable'], s=6, alpha=.22, linewidths=0)
        ax.scatter(points.loc[~unknown, 'pc_1'], points.loc[~unknown, 'pc_2'],
                   c=points.loc[~unknown, field].map(colors), s=15, alpha=.85, linewidths=0)
        counts = points[field].value_counts()
        handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5,
                          label=f'{label} ({counts[label]:,})') for label, color in colors.items() if label in counts]
        ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5), frameon=False,
                  fontsize=8 if field == 'region' else 10, title='Recorded label (units)')
        low = frame[['pc_1', 'pc_2']].min().to_numpy()
        high = frame[['pc_1', 'pc_2']].max().to_numpy()
        padding = (high - low) * .05
        ax.set(title=title, xlabel=f'PC1 ({variance.iloc[0]:.1%} variance)',
               ylabel=f'PC2 ({variance.iloc[1]:.1%} variance)', aspect='equal', xticks=[], yticks=[],
               xlim=(low[0] - padding[0], high[0] + padding[0]),
               ylim=(low[1] - padding[1], high[1] + padding[1]))
        ax.spines[['top', 'right']].set_visible(False)
    known = frame.region.ne('Region unavailable').sum()
    fig.suptitle(f'Pooled NuCLR PCA · brain region · {len(frame):,} units ({known:,} with recorded anatomy)', fontsize=20)
    fig.supxlabel('Same saved PC1/PC2 coordinates as the firing-rate, session, animal, and cell-type plots.\n'
                  'CP: blue · ACB: orange. Unknown regions remain light gray; classifier predictions are not used.', fontsize=11)
    fig.savefig(output / 'brain_region.png', dpi=cfg.dpi, facecolor='white')
    plt.close(fig)
    gallery = output / 'index.html'
    page = gallery.read_text()
    if 'brain_region.png' not in page:
        page = page.replace('</body>', '<h2>Brain region</h2><p>Recorded anatomical labels on the same PCA coordinates.</p>'
                            '<a href="brain_region.png"><img style="max-width:100%" src="brain_region.png"></a></body>')
        gallery.write_text(page)
    print(f'Saved region-colored PCA: {output / "brain_region.png"}', flush=True)


def draw_panel(ax, frame, field, title, cfg, coordinates=('umap_1', 'umap_2'), axis_labels=('UMAP 1', 'UMAP 2')):
    points = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    if field == 'window_rate_hz':
        norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=frame.window_rate_hz.max())
        scatter = ax.scatter(points[coordinates[0]], points[coordinates[1]], c=points.window_rate_hz,
                             cmap='viridis', norm=norm, s=7, alpha=.85, linewidths=0)
        colorbar = ax.figure.colorbar(scatter, ax=ax, shrink=.72, pad=.025)
        colorbar.set_ticks([v for v in [0, 1, 5, 20, 100] if v <= frame.window_rate_hz.max()])
        colorbar.set_label('Firing rate (Hz; log1p color scale)', fontsize=10)
    else:
        if field == 'session_key':
            colors = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('tab20b').colors)
            palette = dict(zip(sorted(frame[field].unique()), colors))
        elif field == 'animal':
            palette = dict(zip(sorted(frame.animal.unique()), ['#2673b8', '#e18424', '#339858', '#9552b0']))
        else:
            palette = {'Unlabeled': '#c9cdd2', 'D1': '#d64c45', 'D2': '#326bc5'}
            extra = set(frame.label) - set(palette)
            if extra:
                raise ValueError(f'Unexpected cell-type labels: {extra}')
            unknown = points.label.eq('Unlabeled')
            ax.scatter(points.loc[unknown, coordinates[0]], points.loc[unknown, coordinates[1]],
                       c=palette['Unlabeled'], s=6, alpha=.3, linewidths=0)
            points = points.loc[~unknown]
        if len(palette) < frame[field].nunique():
            raise ValueError('Insufficient categorical colors')
        ax.scatter(points[coordinates[0]], points[coordinates[1]], c=points[field].map(palette),
                   s=18 if field == 'label' else 7, alpha=.9 if field == 'label' else .8, linewidths=0)
        counts = frame[field].value_counts()
        handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5,
                          label=f'{value} ({counts[value]:,})')
                   for value, color in palette.items() if value in counts]
        ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5),
                  frameon=False, fontsize=7 if field == 'session_key' else 10,
                  title='Animal / session ID (units)' if field == 'session_key' else 'Label (units)')
    low = frame[list(coordinates)].min().to_numpy()
    high = frame[list(coordinates)].max().to_numpy()
    padding = (high - low) * .05
    ax.set(title=title, xlabel=axis_labels[0], ylabel=axis_labels[1], xticks=[], yticks=[], aspect='equal',
           xlim=(low[0] - padding[0], high[0] + padding[0]),
           ylim=(low[1] - padding[1], high[1] + padding[1]))
    ax.spines[['top', 'right']].set_visible(False)


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    frame = pd.read_csv(source, dtype={'animal': str, 'session': str})
    if frame.global_unit_id.duplicated().any() or not np.isfinite(frame[['umap_1', 'umap_2', 'window_rate_hz']]).all().all():
        raise ValueError('Expected unique units with finite coordinates and firing rates')
    if (frame.window_rate_hz < 0).any():
        raise ValueError('Firing rates must be nonnegative')
    frame['session_key'] = frame.animal + ' / ' + frame.session
    frame['label'] = frame.label.fillna('Unlabeled')
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    projection = cfg.get('projection', 'umap')
    coordinates, axis_labels = ('umap_1', 'umap_2'), ('UMAP 1', 'UMAP 2')
    method = 'Coordinates are unchanged from the original pooled UMAP; embeddings and UMAP were not refitted.'
    if projection == 'pca':
        from sklearn.decomposition import PCA
        from src.embeddings.region_classifier import load_embeddings
        from threadpoolctl import threadpool_limits
        metadata, values = load_embeddings(source.parent)
        np.testing.assert_array_equal(metadata.global_unit_id, frame.global_unit_id)
        with threadpool_limits(limits=4):
            model = PCA(svd_solver='full').fit(values)
            scores = model.transform(values)
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite PCA coordinates')
        coordinates = ('pc_1', 'pc_2')
        frame[list(coordinates)] = scores[:, :2]
        ratio = model.explained_variance_ratio_
        axis_labels = (f'PC1 ({ratio[0]:.1%} variance)', f'PC2 ({ratio[1]:.1%} variance)')
        pd.DataFrame({'component': np.arange(1, len(ratio) + 1), 'explained_variance_ratio': ratio,
                      'cumulative_variance_ratio': np.cumsum(ratio)}).to_csv(output / 'explained_variance.csv', index=False)
        frame.to_csv(output / 'pooled_pca_coordinates.csv', index=False)
        method = ('PCA fitted to the same 128D recording-mean embeddings, with feature means subtracted; '
                  'no feature scaling or per-neuron normalization. '
                  f'PC1 explains {ratio[0]:.2%}, PC2 {ratio[1]:.2%}; together {ratio[:2].sum():.2%} of variance.')
        print(method, flush=True)
    elif projection != 'umap':
        raise ValueError('projection must be umap or pca')
    name = projection.upper()
    panels = [('window_rate_hz', 'Firing rate', 'firing_rate'),
              ('session_key', 'Session ID', 'session_id'),
              ('animal', 'Animal ID', 'animal_id'),
              ('label', 'Cell type · recorded D1/D2 labels', 'cell_type')]
    note = (f'Identical pooled {name} coordinates in every panel; one point per recorded unit.\n'
            'Rate = total spikes / total duration of included 10 s pre-optotagging windows, including silent windows.\n'
            'Session colors combine recording fragments from the same animal and session. Unlabeled cell types remain gray.')
    fig, axes = plt.subplots(2, 2, figsize=(21, 17), layout='constrained')
    for ax, (field, title, _) in zip(axes.ravel(), panels):
        draw_panel(ax, frame, field, title, cfg, coordinates, axis_labels)
    fig.suptitle(f'Pooled NuCLR embeddings · {name} · {len(frame):,} units · {frame.session_key.nunique()} sessions · '
                 f'{frame.animal.nunique()} animals', fontsize=21)
    fig.supxlabel(note, fontsize=10)
    fig.savefig(output / 'pooled_metadata_overview.png', dpi=cfg.dpi, facecolor='white')
    plt.close(fig)
    for field, title, filename in panels:
        fig, ax = plt.subplots(figsize=(12, 9), layout='constrained')
        draw_panel(ax, frame, field, title, cfg, coordinates, axis_labels)
        fig.suptitle(f'Pooled NuCLR embeddings · {name} · {len(frame):,} units', fontsize=17)
        fig.supxlabel(note, fontsize=9)
        fig.savefig(output / f'{filename}.png', dpi=cfg.dpi, facecolor='white')
        plt.close(fig)
    page = [f'<!doctype html><meta charset="utf-8"><title>Pooled {name} metadata</title>',
            '<body style="font:16px/1.6 system-ui;max-width:1600px;margin:30px auto;padding:20px">',
            f'<h1>Pooled {name}: firing rate, session, animal, and cell type</h1>',
            f'<p>{len(frame):,} units, {frame.session_key.nunique()} sessions, {frame.animal.nunique()} animals. '
            f'{method}</p>',
            '<p>Firing rate includes silent windows and uses a log1p color scale, labeled in Hz. '
            'Cell types are recorded D1/D2 labels; unknown types are gray. Session IDs include the animal and full session timestamp.</p>',
            '<img style="max-width:100%" src="pooled_metadata_overview.png"><ul>']
    page += [f'<li><a href="{filename}.png">{title}</a></li>' for _, title, filename in panels]
    page += ['</ul></body>']
    (output / 'index.html').write_text('\n'.join(page))
    if projection == 'pca':
        plot_pca_regions(cfg)
    print(f'Saved fixed-coordinate metadata plots: {output}', flush=True)
