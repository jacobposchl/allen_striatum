"""Unsupervised projection of side-balanced reward–omission joint vectors."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from umap import UMAP

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.pooled_data import CONDITIONS


def project(contrast, cfg):
    values = StandardScaler().fit_transform(contrast.astype(float)) if cfg.standardize else contrast
    xy = UMAP(n_neighbors=int(cfg.umap.neighbors), min_dist=float(cfg.umap.min_dist),
              metric=cfg.umap.metric, random_state=int(cfg.seed), n_jobs=1).fit_transform(values)
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite UMAP coordinates.')
    return xy


def plot_separate_regions(contrast, units, cfg, output):
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=float(units.firing_rate.max()))
    colors = {'Unlabeled': ('Untagged', '#c4c4c4'), 'D1': ('D1', '#8534a0'), 'D2': ('D2', '#008637')}
    for region in cfg.separate_regions:
        selected = units.ccf_acronym.eq(region).to_numpy()
        metadata = units.loc[selected, ['id', 'ccf_acronym', 'label', 'firing_rate']].reset_index(drop=True)
        xy = project(contrast[selected], cfg)
        values = StandardScaler().fit_transform(contrast[selected].astype(float)) if cfg.standardize else contrast[selected]
        pca = PCA(n_components=6, svd_solver='full')
        scores = pca.fit_transform(values)
        variance = pca.explained_variance_ratio_
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite PCA coordinates.')
        metadata['umap_1'], metadata['umap_2'] = xy.T
        for component in range(6):
            metadata[f'pc_{component + 1}'] = scores[:, component]
        metadata.to_csv(output / f'{region.lower()}_neuron_coordinates.csv', index=False)
        pd.DataFrame(dict(component=np.arange(1, 7), explained_variance_ratio=variance,
                          cumulative_variance_ratio=variance.cumsum())).to_csv(
                              output / f'{region.lower()}_pca_variance.csv', index=False)
        fig, axes = plt.subplots(2, 4, figsize=(16, 9), sharex='col', sharey='col')
        fig.subplots_adjust(left=.08, right=.93, bottom=.08, top=.82, wspace=.35, hspace=.32)
        order = np.random.default_rng(int(cfg.seed)).permutation(len(metadata))
        for column, coordinates in enumerate([xy, scores[:, :2], scores[:, 2:4], scores[:, 4:6]]):
            for stored, (label, color) in colors.items():
                rows = order[metadata.label.to_numpy()[order] == stored]
                axes[0, column].scatter(*coordinates[rows].T, s=32, color=color, alpha=.9, linewidths=.3,
                                       edgecolors='white', label=f'{label} (n={len(rows)})')
            im = axes[1, column].scatter(*coordinates[order].T, c=metadata.firing_rate.to_numpy()[order],
                                         cmap='viridis', norm=norm, s=32, alpha=.9, linewidths=.3, edgecolors='white')
            if column == 0:
                xlabel, ylabel, title = 'UMAP 1', 'UMAP 2', 'UMAP'
                axes[0, column].set(xticks=[], yticks=[])
            else:
                first = 2 * (column - 1)
                xlabel = f'PC{first + 1} ({variance[first]:.1%})'
                ylabel = f'PC{first + 2} ({variance[first + 1]:.1%})'
                title = f'PC{first + 1} vs PC{first + 2}'
                for ax in axes[:, column]:
                    ax.xaxis.set_major_locator(MaxNLocator(4))
                    ax.yaxis.set_major_locator(MaxNLocator(4))
                    ax.axhline(0, color='#dddddd', lw=.6, zorder=0)
                    ax.axvline(0, color='#dddddd', lw=.6, zorder=0)
            axes[0, column].set_title(title, pad=12)
            for ax in axes[:, column]:
                ax.set(xlabel=xlabel, ylabel=ylabel)
                ax.spines[['top', 'right']].set_visible(False)
                ax.set_box_aspect(1)
        bar = fig.colorbar(im, cax=fig.add_axes([.95, .11, .012, .27]))
        ticks = [x for x in [0, 1, 3, 10, 30, 100] if x <= norm.vmax]
        bar.set_ticks(ticks)
        bar.set_ticklabels([str(x) for x in ticks])
        bar.set_label('Hz · log color scale')
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.5, .915), ncol=3, frameon=False, fontsize=11)
        fig.text(.018, .66, 'Cell type', rotation=90, ha='center', va='center', fontsize=14)
        fig.text(.018, .25, 'Mean firing rate', rotation=90, ha='center', va='center', fontsize=14)
        fig.suptitle(f'December 10 · {region} · Reward − omission representation\n1 dot = 1 neuron · {len(metadata)} neurons', fontsize=17, y=.99)
        path = output / f'{region.lower()}_outcome_umap_pca.png'
        fig.savefig(path, dpi=int(cfg.dpi))
        plt.close(fig)
        print(f'Separate {region} fit: first six PCs explain {variance.sum():.1%}; {path.resolve()}', flush=True)


def plot_cp_directions(contrast, units, cfg, output):
    dimensions = int(cfg.umap.expanded_dimensions)
    if dimensions < 2 or dimensions % 2:
        raise ValueError('Expanded UMAP dimensions must be a positive even number of at least two.')
    colors = {'Unlabeled': ('Untagged', '#c4c4c4'), 'D1': ('D1', '#8534a0'), 'D2': ('D2', '#008637')}
    for tagged_only in [False, True]:
        selected = units.ccf_acronym.eq('CP')
        if tagged_only:
            selected &= units.label.isin(['D1', 'D2'])
        metadata = units.loc[selected, ['id', 'label', 'firing_rate']].reset_index(drop=True)
        values = contrast[selected.to_numpy()].astype(float)
        if cfg.standardize:
            values = StandardScaler().fit_transform(values)
        coordinates = UMAP(n_components=dimensions, n_neighbors=int(cfg.umap.neighbors),
                           min_dist=float(cfg.umap.min_dist), metric=cfg.umap.metric,
                           random_state=int(cfg.seed), n_jobs=1).fit_transform(values)
        if not np.isfinite(coordinates).all():
            raise ValueError('Nonfinite expanded UMAP coordinates.')
        for dimension in range(dimensions):
            metadata[f'umap_{dimension + 1}'] = coordinates[:, dimension]
        name = f'cp_{"tagged" if tagged_only else "all"}_umap_{dimensions}d'
        metadata.to_csv(output / f'{name}_coordinates.csv', index=False)
        fig, axes = plt.subplots(1, dimensions // 2, figsize=(14, 5), squeeze=False)
        fig.subplots_adjust(left=.05, right=.99, top=.73, bottom=.12, wspace=.22)
        order = np.random.default_rng(int(cfg.seed)).permutation(len(metadata))
        for column, ax in enumerate(axes[0]):
            first = 2 * column
            for stored, (label, color) in colors.items():
                rows = order[metadata.label.to_numpy()[order] == stored]
                if not len(rows):
                    continue
                ax.scatter(coordinates[rows, first], coordinates[rows, first + 1],
                           s=45 if tagged_only else 36, color=color, alpha=.9,
                           linewidths=.35, edgecolors='white', label=f'{label} (n={len(rows)})')
            ax.set(xlabel=f'UMAP {first + 1}', ylabel=f'UMAP {first + 2}', xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_aspect('equal', adjustable='box')
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.5, .82), ncol=len(names), frameon=False)
        group = 'Tagged neurons only' if tagged_only else 'All CP neurons'
        fig.suptitle(f'December 10 · CP · Reward − omission representation\n{group} · {len(metadata)} neurons · {dimensions}-dimensional UMAP', fontsize=17, y=.98)
        fig.savefig(output / f'{name}.png', dpi=int(cfg.dpi), bbox_inches='tight', pad_inches=.15)
        plt.close(fig)
        print(f'{name}: {len(metadata)} neurons; independently fitted without cell-type supervision.', flush=True)


def run(cfg, cp_directions=False):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    torch.set_num_threads(int(cfg.cpu_threads))
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    trials, units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    masks = [trials.condition.eq(condition).to_numpy() for condition in CONDITIONS]
    if not all(mask.any() for mask in masks):
        raise ValueError('All four conditions are required.')
    lr, rr, lo, ro = [joint[mask].mean(0) for mask in masks]
    contrast = .5 * (lr + rr - lo - ro)
    # Verify against the feature actually used in the preceding linear probe.
    labeled = units.label.isin(['D1', 'D2']).to_numpy()
    old_metadata = pd.read_csv(source / 'cell_type_decoding/neurons.csv')
    np.testing.assert_array_equal(units.loc[labeled, 'id'], old_metadata.id)
    with np.load(source / 'cell_type_decoding/cache/features.npz') as saved:
        width = contrast.shape[1]
        np.testing.assert_allclose(contrast[labeled], saved['joint_contrasts'][:, width:2 * width],
                                   rtol=1e-4, atol=1e-5)
    if not np.isfinite(contrast).all():
        raise ValueError('Nonfinite contrast features.')
    if cp_directions:
        plot_cp_directions(contrast, units, cfg, output)
        return
    xy = project(contrast, cfg)
    frame = units[['id', 'ccf_acronym', 'label', 'firing_rate']].copy()
    frame['umap_1'], frame['umap_2'] = xy.T
    frame['outcome_vector_norm'] = np.linalg.norm(contrast, axis=1)
    frame.to_csv(output / 'neuron_coordinates.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharex=True, sharey=True, constrained_layout=True)
    rng = np.random.default_rng(int(cfg.seed))
    order = rng.permutation(len(units))
    anatomy = {'CP': '#c99415', 'ACB': '#344e68'}
    labels = {'Unlabeled': ('Untagged', '#c4c4c4'), 'D1': ('D1', '#8534a0'), 'D2': ('D2', '#008637')}
    for region, color in anatomy.items():
        rows = order[units.ccf_acronym.to_numpy()[order] == region]
        axes[0].scatter(*xy[rows].T, s=32, color=color, alpha=.85, linewidths=.25,
                        edgecolors='white', label=f'{region} (n={len(rows)})')
    for stored, (label, color) in labels.items():
        rows = order[units.label.to_numpy()[order] == stored]
        axes[1].scatter(*xy[rows].T, s=34, color=color, alpha=.9, linewidths=.3,
                        edgecolors='white', label=f'{label} (n={len(rows)})')
    rate = units.firing_rate.to_numpy(float)
    if not np.isfinite(rate).all() or (rate < 0).any():
        raise ValueError('Mean recording firing rates must be finite and nonnegative.')
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=float(rate.max()))
    im = axes[2].scatter(*xy[order].T, c=rate[order], cmap='viridis', norm=norm,
                         s=32, alpha=.9, linewidths=.25, edgecolors='white')
    bar = fig.colorbar(im, ax=axes[2], fraction=.045, pad=.02)
    ticks = [x for x in [0, 1, 3, 10, 30, 100] if x <= rate.max()]
    bar.set_ticks(ticks)
    bar.set_ticklabels([str(x) for x in ticks])
    bar.set_label('Hz · log color scale')
    for ax, title in zip(axes, ['Anatomical region', 'Cell type', 'Mean recording firing rate']):
        ax.set(title=title, xlabel='UMAP 1', xticks=[], yticks=[])
        ax.set_title(title, pad=30)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_aspect('equal', adjustable='box')
    axes[0].set_ylabel('UMAP 2')
    for ax in axes[:2]:
        ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2 if ax is axes[0] else 3, fontsize=9)
    fig.suptitle('December 10 · Reward − omission representation\n1 dot = 1 neuron', fontsize=18)
    fig.savefig(output / 'outcome_contrast_umap.png', dpi=int(cfg.dpi))
    plt.close(fig)
    plot_separate_regions(contrast, units, cfg, output)
    print(f'Plotted {len(units)} neurons from epoch {checkpoint["epoch"]}; standardize={cfg.standardize}.', flush=True)
    print(units.groupby(['ccf_acronym', 'label']).size().to_string(), flush=True)
    print(f'Figure: {(output / "outcome_contrast_umap.png").resolve()}', flush=True)
