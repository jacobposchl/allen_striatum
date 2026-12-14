"""Noise-adjusted variability overview and raw/fit/shape example galleries."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.experiments.responses.dunl_kernel_occupancy_plot import CELL_COLORS


def gallery(ids, table, meta, counts, rates, shapes, times, output, name):
    fig, axes = plt.subplots(len(ids), 3, figsize=(13, 2.6*len(ids)), squeeze=False,
                              sharex=True, layout='constrained')
    dt = float(np.median(np.diff(times)))
    edges = [times[0]-dt/2, times[-1]+dt/2]
    for row, unit in enumerate(ids):
        neuron = table.set_index('unit_index').loc[unit]
        take = meta.unit_index.eq(unit).to_numpy()
        raw, fitted = counts[take]/dt, rates[take]
        normalized = shapes[take]*np.sqrt(len(times))
        normalized = normalized.copy()
        normalized[~meta.loc[take, 'shape_defined'].to_numpy()] = np.nan
        limit = max(1, float(np.percentile(np.r_[raw.ravel(), fitted.ravel()], 99.5)))
        n = len(raw)
        for column, (values, title) in enumerate([(raw, 'Raw'), (fitted, 'DUNL reconstruction'),
                                                 (normalized, 'Normalized shape')]):
            ax = axes[row, column]
            cmap = plt.get_cmap('RdBu_r' if column == 2 else 'magma').copy()
            cmap.set_bad('#cfcfcf')
            image = ax.imshow(values, interpolation='nearest', aspect='auto', origin='upper',
                extent=[*edges, n+.5, .5], cmap=cmap, vmin=-3 if column == 2 else 0,
                vmax=3 if column == 2 else limit)
            ax.axvline(0, color='.5' if column == 2 else 'white', ls=':', lw=.7)
            ax.set_title(title, fontsize=10)
            ax.set(xticks=[0, 1, 2, 3, 4, 5])
            if column == 0:
                label = neuron.label.replace('Unlabeled', 'Untagged')
                ax.set_title(f'#{unit} · {label} · {neuron.ccf_acronym} — Raw', fontsize=10)
                ax.set_ylabel('Test trial (chronological)')
                ax.set_yticks([1, *range(20, n+1, 20)])
            else:
                ax.set_yticks([])
            if row == len(ids)-1:
                ax.set_xlabel('Time from go cue (s)')
            if column == 1:
                fig.colorbar(image, ax=axes[row, :2], label='Hz', shrink=.85, pad=.015, extend='max')
            elif column == 2:
                fig.colorbar(image, ax=ax, label='Normalized rate', shrink=.85, pad=.015, extend='both')
    fig.savefig(output/name, dpi=190, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def draw(table, meta, counts, rates, shapes, times, top_ids, stable_ids, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    ranked = table[table.variability_rank.notna()].sort_values('variability_rank')
    top = ranked.head(12)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
    axes[0].barh(np.arange(len(top)), top.excess_variability,
        color=[CELL_COLORS[label] for label in top.label])
    axes[0].set(yticks=np.arange(len(top)), yticklabels=[
        f'#{r.unit_index} · {r.label.replace("Unlabeled", "Untagged")} · {r.ccf_acronym}' for r in top.itertuples()],
        xlabel='Shape variability above fixed-shape noise', title='Most variable response shapes')
    axes[0].invert_yaxis()
    axes[0].grid(axis='x', alpha=.15)
    limit = max(ranked.shape_variability.max(), ranked.noise_variability.max())*1.04
    axes[1].plot([0, limit], [0, limit], ls='--', color='.5', lw=1)
    for label, color in CELL_COLORS.items():
        part = ranked[ranked.label == label]
        axes[1].scatter(part.noise_variability, part.shape_variability, color=color, s=12,
                        alpha=.6, linewidths=0, label=label.replace('Unlabeled', 'Untagged'))
    axes[1].set(xlabel='Variability expected from fixed-shape noise', ylabel='Observed shape variability',
        title='Each point is one neuron', xlim=(0, limit), ylim=(0, limit))
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=.15)
    fig.savefig(output/'variability_ranking.png', dpi=200, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)
    gallery(top_ids[:3], table, meta, counts, rates, shapes, times, output, 'most_variable_neurons_1.png')
    gallery(top_ids[3:], table, meta, counts, rates, shapes, times, output, 'most_variable_neurons_2.png')
    gallery(stable_ids, table, meta, counts, rates, shapes, times, output, 'stable_shape_examples.png')
