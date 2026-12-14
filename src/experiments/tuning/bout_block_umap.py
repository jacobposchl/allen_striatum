"""Family-specific UMAPs of the same centered block responses used by PCA."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from umap import UMAP

from src.data.io import resolve
from src.experiments.tuning.bout_pc1_trajectories import FAMILIES


def run(cfg, bin_size_ms):
    output = resolve(cfg.output) / f'within_neuron_pca_{bin_size_ms:g}ms'
    settings = OmegaConf.load(resolve(cfg.pca_config))
    metadata = pd.read_csv(output / 'block_pc_scores.csv')
    tables = []
    for family in FAMILIES:
        table = metadata.loc[metadata.condition.eq(family)].reset_index(drop=True).copy()
        with np.load(output / 'cache' / f'{family}_pca.npz') as data:
            np.testing.assert_allclose(data['bin_size_ms'], bin_size_ms)
            np.testing.assert_array_equal(data['unit_id'], table.unit_id)
            np.testing.assert_array_equal(data['block_id'], table.block_id)
            lookup = pd.Index(data['neuron_ids']).get_indexer(data['unit_id'])
            assert (lookup >= 0).all()
            x = data['normalized_vectors']-data['neuron_means'][lookup]
            np.testing.assert_allclose((x-data['mean']) @ data['components'][0], table.pc1, atol=1e-12)
            assert np.isfinite(x).all()
        print(f'{family}: embedding {len(x):,} vectors with {x.shape[1]} features...', flush=True)
        with threadpool_limits(limits=int(settings.cpu_threads)):
            coordinates = UMAP(n_components=2, n_neighbors=int(settings.n_neighbors),
                               min_dist=float(settings.min_dist), metric=str(cfg.within_umap_metric),
                               random_state=int(settings.seed), n_jobs=1).fit_transform(x)
        assert coordinates.shape == (len(x), 2) and np.isfinite(coordinates).all()
        table['umap1'], table['umap2'] = coordinates.T
        tables.append(table[['condition', 'unit_id', 'block_id', 'region', 'cell_type',
                             'recording_min', 'pc1', 'umap1', 'umap2']])
        print(f'{family}: complete', flush=True)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(output / 'within_neuron_umap_coordinates.csv', index=False)
    plot_coordinates(table, cfg, settings, output, bin_size_ms)


def plot_coordinates(table, cfg, settings, output, bin_size_ms):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.subplots_adjust(left=.06, right=.91, bottom=.12, top=.85, hspace=.27, wspace=.35)
    for ax, family in zip(axes.flat, FAMILIES):
        family_table = table.loc[table.condition.eq(family)].reset_index(drop=True)
        coordinates = family_table[['umap1', 'umap2']].to_numpy()
        limit = float(family_table.pc1.abs().max())
        # Draw in a reproducible shuffled order so late trials are not always on top.
        order = np.random.default_rng(int(settings.seed)).permutation(len(family_table))
        scatter = ax.scatter(coordinates[order, 0], coordinates[order, 1], c=family_table.pc1.to_numpy()[order],
                             cmap='RdBu', vmin=-limit, vmax=limit, s=8, alpha=.8, linewidths=0)
        ax.set(title=f'{family.replace("_", " · ").upper()}\n{len(family_table):,} neuron–block responses · {family_table.unit_id.nunique()} neurons',
               xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
        fig.colorbar(scatter, ax=ax, fraction=.035, pad=.025, label='Within-neuron PC1 score')
    fig.suptitle(f'Within-neuron response vectors · {bin_size_ms:g}-ms bins', fontsize=23, y=.97)
    fig.text(.5, .91, f'December 10 · One dot = one neuron in one {int(cfg.block_trials)}-trial block · Color = PC1 score',
             ha='center', fontsize=12)
    fig.text(.5, .03, 'Normalized onset + offset vectors, centered within each neuron; all dimensions used, with no PCA reduction.\n'
             f'{str(cfg.within_umap_metric).capitalize()} distance · {int(settings.n_neighbors)} neighbors · min_dist = {float(settings.min_dist):g} · seed = {int(settings.seed)}\n'
             'Separate UMAPs and PCAs per family: map coordinates and PC meanings are not aligned across panels.',
             ha='center', fontsize=10, linespacing=1.5)
    path = output / 'within_neuron_umap_pc1.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(path, flush=True)


def plot_annotations(cfg, bin_size_ms):
    """Recolor fixed coordinates; never refit UMAP or alter the input vectors."""
    output = resolve(cfg.output) / f'within_neuron_pca_{bin_size_ms:g}ms'
    coordinates = pd.read_csv(output / 'within_neuron_umap_coordinates.csv')
    metadata = pd.read_csv(output / 'block_pc_scores.csv')
    keys = ['condition', 'unit_id', 'block_id']
    table = coordinates[keys+['umap1', 'umap2']].merge(metadata, on=keys, how='left',
                                                    validate='one_to_one', indicator=True, sort=False)
    assert table['_merge'].eq('both').all() and len(table) == len(coordinates)
    np.testing.assert_array_equal(table[['umap1', 'umap2']], coordinates[['umap1', 'umap2']])
    for column in ['region', 'cell_type', 'recording_min', 'pc1']:
        np.testing.assert_array_equal(table[column], coordinates[column])
    numeric = ['recording_min', 'response_rate_hz', 'chosen_reward_probability']
    assert np.isfinite(table[numeric]).all().all()
    assert table.chosen_reward_probability.between(0, 1).all()
    assert table.response_rate_hz.ge(0).all()
    palettes = {'region': {'CP': '#cf9d23', 'ACB': '#344e66'},
                'cell_type': {'Unlabeled': '#c4c4c4', 'D1': '#843ba5', 'D2': '#009248'}}
    assert set(table.region) <= set(palettes['region'])
    assert set(table.cell_type) <= set(palettes['cell_type'])
    specs = [
        ('recording_min', 'Recording time', 'Recording time (min)', 'viridis', float(table.recording_min.max()),
         'Color: mean bout-onset recording time across the five trials in each block.'),
        ('region', 'Anatomical region', '', None, None, 'Color: CP or ACB annotation for each neuron.'),
        ('cell_type', 'Cell type', '', None, None, 'Color: D1, D2, or untagged; tagged points drawn over gray untagged points.'),
        ('response_rate_hz', 'Mean firing rate', 'Observed firing rate (Hz)', 'viridis', float(table.response_rate_hz.max()),
         'Color: mean observed firing rate from 0 to 3 s after bout onset, averaged across the five trials. Linear scale; no clipping.'),
        ('chosen_reward_probability', 'Chosen-side reward probability', 'Chosen-side reward probability', 'viridis', 1.,
         'Color: mean task reward probability on the chosen side across the five trials; not the observed reward fraction.')]
    for column, title, color_label, cmap, maximum, description in specs:
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        fig.subplots_adjust(left=.06, right=.87 if cmap else .96, bottom=.12, top=.85,
                            hspace=.27, wspace=.16)
        norm = Normalize(vmin=0, vmax=maximum) if cmap else None
        for ax, family in zip(axes.flat, FAMILIES):
            selected = table.loc[table.condition.eq(family)].copy()
            selected = selected.iloc[np.random.default_rng(42).permutation(len(selected))]
            if cmap:
                im = ax.scatter(selected.umap1, selected.umap2, c=selected[column], cmap=cmap, norm=norm,
                                s=8, alpha=1, linewidths=0)
            else:
                if column == 'cell_type':
                    selected = selected.sort_values('cell_type', key=lambda s: s.ne('Unlabeled'), kind='stable')
                ax.scatter(selected.umap1, selected.umap2, c=selected[column].map(palettes[column]),
                           s=8, alpha=1, linewidths=0)
                handles = [Line2D([], [], marker='o', linestyle='none', markerfacecolor=color,
                                  markeredgewidth=0, markersize=6, label='Untagged' if label == 'Unlabeled' else label)
                           for label, color in palettes[column].items()]
                ax.legend(handles=handles, loc='upper right', fontsize=9, framealpha=.95)
            ax.set(title=f'{family.replace("_", " · ").upper()}\n{len(selected):,} neuron–block responses · {selected.unit_id.nunique()} neurons',
                   xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
            # Match the original scatter's 5% coordinate padding in every recoloring.
            for axis, values in [('x', selected.umap1), ('y', selected.umap2)]:
                pad = (values.max()-values.min())*.05
                getattr(ax, f'set_{axis}lim')(values.min()-pad, values.max()+pad)
            ax.spines[['top', 'right']].set_visible(False)
        if cmap:
            bar = fig.colorbar(im, cax=fig.add_axes([.90, .24, .016, .48]), label=color_label)
            if column == 'chosen_reward_probability':
                bar.ax.yaxis.set_major_formatter(PercentFormatter(1))
        fig.suptitle(f'100-ms response UMAPs · {title}' if bin_size_ms == 100 else f'{bin_size_ms:g}-ms response UMAPs · {title}',
                     fontsize=23, y=.97)
        fig.text(.5, .91, 'December 10 · Same saved UMAP coordinates · One dot = one neuron in one five-trial block',
                 ha='center', fontsize=12)
        fig.text(.5, .035, description+'\nNormalized onset + offset vectors centered within neuron. Separate embedding per trial family.'+
                 (' Shared color scale across all four panels.' if cmap else ''),
                 ha='center', fontsize=10, linespacing=1.5)
        path = output / f'within_neuron_umap_{column}.png'
        fig.savefig(path, dpi=180, bbox_inches='tight')
        plt.close(fig)
        print(path, flush=True)
    print(f'Validated unchanged coordinates and annotations for all {len(table):,} points.', flush=True)
