"""Consistent metadata coloring for neuron, trial, and neuron–trial maps."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np


PALETTES = {
    'cell_type': {'D1': '#7b3294', 'D2': '#008a45', 'Unlabeled': '#bdbdbd'},
    'region': {'CP': '#c99712', 'ACB': '#344e66'},
    'choice': {'Left': '#0072b2', 'Right': '#d55e00'},
    'outcome': {'Reward': '#009e73', 'Omission': '#e69f00'},
    'condition': {'left_reward': '#cc79a7', 'right_reward': '#7b3294',
                  'left_omission': '#e69f00', 'right_omission': '#009e73'},
    'split': {'train': '#b8c4d2', 'validation': '#7c3aed'},
}

STATIC_COLORS = [('firing_rate_hz', 'Mean response firing rate (Hz)', 'rate'),
    ('cell_type', 'Recorded cell type', 'category'), ('region', 'Anatomical region', 'category'),
    ('choice_contrast_hz', 'Left − right response rate (Hz)', 'signed'),
    ('outcome_contrast_hz', 'Reward − omission response rate (Hz)', 'signed'),
    ('choice_outcome_contrast_hz', 'Choice × outcome contrast (Hz)', 'signed')]
TRIAL_COLORS = [('firing_rate_hz', 'Mean population response rate (Hz)', 'rate'),
    ('choice', 'Choice', 'category'), ('outcome', 'Outcome', 'category'),
    ('condition', 'Choice × outcome', 'category'), ('recording_minute', 'Recording time (min)', 'continuous'),
    ('bout_duration_s', 'Lick-bout duration (s)', 'continuous'),
    ('baseline_rate_hz', 'Mean population baseline rate (Hz)', 'rate'), ('split', 'Training / held-out trial', 'category')]
PAIR_COLORS = [('firing_rate_hz', 'Observed response firing rate (Hz)', 'rate'),
    ('cell_type', 'Recorded cell type', 'category'), ('region', 'Anatomical region', 'category'),
    ('condition', 'Choice × outcome', 'category'), ('choice', 'Choice', 'category'),
    ('outcome', 'Outcome', 'category'), ('recording_minute', 'Recording time (min)', 'continuous'),
    ('split', 'Training / held-out trial', 'category')]


def plot_maps(frame, name, title, note, variance, output, cfg, *, specs=None,
              methods=('pca', 'umap'), outline_validation=True, figure_title=None, pair_column=None):
    if specs is None:
        specs = STATIC_COLORS if name == 'static' else TRIAL_COLORS if name == 'trial' else PAIR_COLORS
    columns = min(len(specs), 3 if name == 'static' else 4)
    rows = (len(specs) + columns - 1) // columns
    order = np.random.default_rng(cfg.seed).permutation(len(frame))
    points = frame.iloc[order]
    size, alpha = (23, .9) if len(frame) < 1000 else (.8, .65)
    if pair_column is not None and not frame.groupby(pair_column).size().eq(2).all():
        raise ValueError('Paired maps require exactly two points per identity')
    for method in methods:
        fig, axes = plt.subplots(rows, columns, figsize=(4.7 * columns, 4.35 * rows),
                                 constrained_layout=True, squeeze=False)
        x, y = points[f'{method}_1'].to_numpy(), points[f'{method}_2'].to_numpy()
        segments = ([group[[f'{method}_1', f'{method}_2']].to_numpy()
                     for _, group in frame.groupby(pair_column)] if pair_column is not None else None)
        for ax, (field, label, kind) in zip(axes.flat, specs):
            if segments is not None:
                ax.add_collection(LineCollection(segments, colors='#777777', linewidths=.6, alpha=.25, zorder=0))
            values = points[field].to_numpy()
            if kind == 'category':
                palette = PALETTES[field]
                unknown = set(values) - set(palette)
                if unknown:
                    raise ValueError(f'Unknown {field} labels: {unknown}')
                ax.scatter(x, y, c=points[field].map(palette), s=size, alpha=alpha, linewidths=0, rasterized=True)
                handles = [Line2D([], [], ls='', marker='o', color=color, markersize=5,
                           label=key if field in ('region', 'cell_type') else key.replace('_', ' · ').title())
                           for key, color in palette.items() if key in values]
                ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.01),
                          ncol=2, fontsize=8, frameon=False)
            else:
                color = np.log1p(values) if kind == 'rate' else values
                cmap = 'RdBu_r' if kind == 'signed' else 'viridis'
                norm = (TwoSlopeNorm(vcenter=0, vmin=-max(abs(values).max(), 1e-6),
                                    vmax=max(abs(values).max(), 1e-6)) if kind == 'signed'
                        else Normalize(vmin=color.min(), vmax=max(color.max(), color.min() + 1e-6)))
                artist = ax.scatter(x, y, c=color, cmap=cmap, norm=norm, s=size,
                                    alpha=alpha, linewidths=0, rasterized=True)
                bar = fig.colorbar(artist, ax=ax, location='bottom', fraction=.045, pad=.035, shrink=.85)
                if kind == 'rate':
                    ticks = np.array([0, .5, 1, 2, 5, 10, 20, 50, 100, 200])
                    ticks = ticks[(ticks >= values.min()) & (ticks <= values.max())]
                    if len(ticks) < 3:
                        ticks = np.linspace(values.min(), values.max(), 4)
                    bar.set_ticks(np.log1p(ticks), labels=[f'{tick:.2g}' for tick in ticks])
                bar.ax.tick_params(labelsize=8)
            if name == 'trial' and outline_validation:
                held = points.split.eq('validation').to_numpy()
                ax.scatter(x[held], y[held], s=size + 6, facecolors='none', edgecolors='#222222', linewidths=.55)
            ax.set_title(label, fontsize=12, pad=44 if kind == 'category' else 10)
            ax.spines[['top', 'right']].set_visible(False)
            if method == 'pca':
                ax.set_xlabel(f'PC1 ({variance[0]:.1%})', fontsize=9)
                ax.set_ylabel(f'PC2 ({variance[1]:.1%})', fontsize=9)
                ax.tick_params(labelsize=8)
            else:
                ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        for ax in axes.flat[len(specs):]:
            ax.set_visible(False)
        fig.suptitle(figure_title if figure_title is not None else
                     f'December 10 · {title} · {method.upper()}\n{len(frame):,} points · Same coordinates in every panel', fontsize=17)
        if note is not None:
            fig.supxlabel(note + '\nRate colors use log(1 + Hz); projections retain the original feature scales.', fontsize=9)
        fig.savefig(output / f'{name}_{method}.png', dpi=cfg.plot.dpi)
        plt.close(fig)
