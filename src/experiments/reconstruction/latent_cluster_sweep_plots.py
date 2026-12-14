"""Clustering sweep figures and a gallery with explicit sampling provenance."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster._hdbscan._tree import _condense_tree


def condensed_hierarchy(ax, linkage, minimum_size):
    dtype = [('left_node', '<i8'), ('right_node', '<i8'), ('value', '<f8'), ('cluster_size', '<i8')]
    hierarchy = np.empty(len(linkage), dtype=dtype)
    for i, name in enumerate(hierarchy.dtype.names):
        hierarchy[name] = linkage[:, i]
    tree = _condense_tree(hierarchy, minimum_size)
    edges = tree[tree['cluster_size'] > 1]
    root = int(tree['parent'].min())
    children = {int(parent): edges['child'][edges['parent'] == parent].astype(int).tolist()
                for parent in np.unique(tree['parent'])}
    positions, leaves = {}, []

    def position(node):
        if not children.get(node):
            positions[node] = len(leaves)
            leaves.append(node)
        else:
            positions[node] = np.mean([position(child) for child in children[node]])
        return positions[node]

    position(root)
    finite = tree['value'][np.isfinite(tree['value'])]
    ceiling = finite.max() if len(finite) else 1.
    for node, x in positions.items():
        incoming = edges[edges['child'] == node]
        birth = incoming['value'][0] if len(incoming) else 0.
        size = incoming['cluster_size'][0] if len(incoming) else len(linkage) + 1
        outgoing = tree['value'][tree['parent'] == node]
        death = min(outgoing.max(), ceiling) if len(outgoing) else birth
        ax.plot([x, x], [birth, death], color='#7c3aed', lw=1 + np.log10(size), solid_capstyle='butt')
        ax.text(x, death, f'{size:,}', ha='center', va='bottom', fontsize=8)
        for edge in edges[edges['parent'] == node]:
            ax.plot([x, positions[int(edge['child'])]], [edge['value'], edge['value']], color='#64748b', lw=1)
    ax.set(xlim=(-.6, max(len(leaves)-.4, .6)), ylim=(0, ceiling*1.12), xticks=[],
           xlabel='Cluster branches · labels = points at birth', ylabel='Density level λ (inverse distance)')
    if len(positions) == 1:
        ax.text(.5, .6, 'No split survives\nthis minimum cluster size', transform=ax.transAxes, ha='center', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)


def kmeans_figure(cfg):
    output = Path(cfg.output)
    table = pd.read_csv(output / 'kmeans/stability_summary.csv')
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for col, space in enumerate(('trial', 'joint')):
        frame = table[table.space.eq(space)].sort_values('k')
        for row, metric in enumerate(('adjusted_rand', 'rand')):
            ax = axes[row, col]
            actual = frame[frame.k.gt(1)]
            ax.fill_between(actual.k, actual[f'{metric}_p025'], actual[f'{metric}_p975'], color='#7c3aed', alpha=.16)
            ax.plot(actual.k, actual[f'{metric}_mean'], 'o-', color='#7c3aed')
            ax.scatter([1], [1], facecolors='none', edgecolors='#64748b', s=65)
            ax.annotate('Trivial K=1', (1, 1), (1.4, .84 if row else .92), fontsize=10, color='#64748b',
                        arrowprops=dict(arrowstyle='-', color='#64748b'))
            ax.set(xlabel='Number of clusters (K)', ylabel='Adjusted Rand index' if row == 0 else 'Ordinary Rand index',
                   title=f'{space.title()} latents · '+('Chance-adjusted agreement' if row == 0 else 'Unadjusted pair agreement'),
                   xticks=range(1, 11), ylim=(-.05, 1.04))
            ax.grid(alpha=.2)
    fig.suptitle('December 10 · Repulsion model · KMeans stability\n50 paired recording-time-block resamples; mean and 2.5–97.5% sensitivity range', fontsize=15)
    fig.savefig(output / 'kmeans_stability_by_k.png', dpi=cfg.plot_dpi)
    plt.close(fig)


def density_figures(cfg):
    output = Path(cfg.output)
    table = pd.read_csv(output / 'hdbscan/parameter_grid.csv')
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for row, space in enumerate(('trial', 'joint')):
        for col, method in enumerate(('eom', 'leaf')):
            ax = axes[row, col]
            frame = table[table.space.eq(space) & table.selection.eq(method)]
            sizes, samples = sorted(frame.min_cluster_size.unique()), sorted(frame.min_samples.unique())
            noise = frame.pivot(index='min_cluster_size', columns='min_samples', values='noise_fraction').loc[sizes, samples]
            counts = frame.pivot(index='min_cluster_size', columns='min_samples', values='clusters').loc[sizes, samples]
            artist = ax.imshow(1 - noise.to_numpy(), cmap='Blues', vmin=0, vmax=1, aspect='auto')
            for i in range(len(sizes)):
                for j in range(len(samples)):
                    ax.text(j, i, f'{counts.iloc[i,j]} groups\n{noise.iloc[i,j]:.0%} noise', ha='center', va='center',
                            color='white' if noise.iloc[i,j] < .4 else 'black', fontsize=11)
            ax.set(xticks=range(len(samples)), xticklabels=samples, yticks=range(len(sizes)), yticklabels=sizes,
                   xlabel='min_samples', ylabel='Minimum cluster size',
                   title=f'{space.title()} · '+('Broad groups (EOM)' if method == 'eom' else 'Fine leaf groups'))
    fig.colorbar(artist, ax=axes, shrink=.75, label='Fraction assigned to a cluster')
    fig.suptitle('HDBSCAN parameter sensitivity · Full latent dimensions\nTrial: 444 training trials · Joint: 15,900 training neuron–trial pairs', fontsize=15)
    fig.savefig(output / 'hdbscan_parameter_grid.png', dpi=cfg.plot_dpi)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for row, space in enumerate(('trial', 'joint')):
        frame = pd.read_csv(output / 'hdbscan' / f'{space}_assignments.csv')
        size = cfg.hdbscan[f'{space}_min_cluster_sizes'][1]
        samples = cfg.hdbscan[f'{space}_min_samples'][1]
        for col, method in enumerate(('eom', 'leaf')):
            ax = axes[row, col]
            labels = frame[f'mcs{size}_ms{samples}_{method}'].to_numpy()
            noise = labels < 0
            ax.scatter(frame.umap_1[noise], frame.umap_2[noise], color='#d1d5db', s=10 if row == 0 else 1, alpha=.6)
            selected = ~noise
            if selected.any():
                ax.scatter(frame.umap_1[selected], frame.umap_2[selected], c=labels[selected], cmap='tab20',
                           s=15 if row == 0 else 2, linewidths=0, alpha=.9)
            groups = len(np.unique(labels[selected]))
            ax.set(title=f'{space.title()} · {method.upper()} · {groups} groups · {noise.mean():.1%} noise\n'
                   f'min_cluster_size={size}, min_samples={samples}', xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('HDBSCAN labels overlaid on the existing UMAPs\nFits use full latent dimensions; gray = unassigned/noise; training points only', fontsize=15)
    fig.savefig(output / 'hdbscan_umap_overlays.png', dpi=cfg.plot_dpi)
    plt.close(fig)

    cases = [('trial_linkage.npy', 20, 'Trial · min_cluster_size=20, min_samples=10'),
             ('joint_linkage.npy', 160, 'Joint · min_cluster_size=160, min_samples=30')]
    if (output / 'hdbscan/joint_small_group_linkage.npy').exists():
        cases.append(('joint_small_group_linkage.npy', 20, 'Joint · smaller groups: size=20, samples=5'))
    fig, axes = plt.subplots(len(cases), 1, figsize=(14, 4.2*len(cases)), constrained_layout=True)
    for ax, (name, size, title) in zip(axes, cases):
        condensed_hierarchy(ax, np.load(output / 'hdbscan' / name), size)
        ax.set_title(title)
    fig.suptitle('HDBSCAN condensed density hierarchies\nSmall point branches pruned; line width reflects log(point count at birth)', fontsize=15)
    fig.savefig(output / 'hdbscan_hierarchies.png', dpi=cfg.plot_dpi)
    plt.close(fig)


def report(cfg):
    output = Path(cfg.output)
    kmeans_figure(cfg)
    density_figures(cfg)
    summary = pd.read_csv(output / 'kmeans/stability_summary.csv')
    columns = ['space', 'k', 'adjusted_rand_mean', 'adjusted_rand_p025', 'adjusted_rand_p975', 'rand_mean']
    density = pd.read_csv(output / 'hdbscan/parameter_grid.csv')
    resampling = pd.read_csv(output / 'hdbscan/block_subsampling.csv')
    stability = resampling.groupby('space').agg(mean_clusters=('clusters', 'mean'),
        mean_noise_fraction=('noise_fraction', 'mean'), mean_common_assigned_fraction=('common_assigned_fraction', 'mean'),
        mean_ari_common_assigned=('ari_common_assigned', 'mean'), valid_refits=('ari_common_assigned', 'count')).reset_index()
    stability.to_csv(output / 'hdbscan/subsampling_summary.csv', index=False)
    figures = [('kmeans_stability_by_k', 'KMeans: K=1–10'), ('hdbscan_parameter_grid', 'HDBSCAN: parameter sensitivity'),
               ('hdbscan_umap_overlays', 'HDBSCAN: selected groupings'), ('hdbscan_hierarchies', 'Density hierarchy')]
    sections = ''.join(f'<h2>{title}</h2><a href="{name}.png"><img src="{name}.png"></a>' for name, title in figures)
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Repulsion model · Clustering methods</title>
<style>body{font:17px system-ui;max-width:1500px;margin:30px auto;padding:20px}img{width:100%}p{line-height:1.6}td,th{padding:6px;border:1px solid #ccc}table{border-collapse:collapse}</style>
<h1>December 10 · Repulsion model only · Cluster-method sweep</h1>
<p>Best checkpoint: epoch 99, frozen. Native 64D trial latents and 256D decoder hidden activity; no PCA, whitening, or UMAP used to fit clusters.</p>
<p>KMeans fits 444 training trials (141,192 neuron–trial points for joint). Each K has 50 paired resamples of ten recording-time blocks,
with ten KMeans starts. Stability is agreement with that K's full-training reference on the same 79 held-out trials (25,122 joint points).
K=1 is trivially perfect. Shading shows resampling sensitivity, not a population confidence interval. Ordinary Rand index can remain high
as K grows because many point pairs belong to different groups in both partitions; adjusted Rand corrects for chance.</p>
<p>HDBSCAN uses all 444 training trial latents and a fixed equal-per-neuron sample of 50 training trials (15,900 joint points).
Three minimum cluster sizes and three min_samples values are inspected for EOM and leaf selection. No forced single cluster.
The exact density hierarchy is reused across selection settings. Overlays display these training points on the existing UMAP coordinates.</p>
<p>At the middle density settings, 20 subsamples retain eight of ten time blocks without replacement. HDBSCAN stability is measured
on retained training points assigned in both fits and reported with coverage. It is not directly comparable to KMeans held-out stability.
Undefined common-assigned ARI means fewer than two shared groups; all-noise agreement is not evidence of stable biological groups.</p>
<p><a href="https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html">HDBSCAN implementation documentation</a></p>'''
        + sections + '<h2>KMeans numerical results</h2>' + summary[columns].round(4).to_html(index=False)
        + '<h2>HDBSCAN subsampling</h2>' + stability.round(4).to_html(index=False)
        + '<p><a href="kmeans/stability_resamples.csv">All KMeans resamples</a> · '
          '<a href="kmeans/cluster_separation.csv">Cluster sizes and silhouettes</a> · '
          '<a href="hdbscan/parameter_grid.csv">HDBSCAN grid</a> · <a href="hdbscan/block_subsampling.csv">HDBSCAN subsamples</a></p>')
    controls = output / 'hdbscan/smaller_group_controls.csv'
    if controls.exists():
        extra = pd.read_csv(controls)
        assignments = pd.read_csv(output / 'hdbscan/smaller_group_assignments.csv')
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
        composition = []
        for row, (size, samples) in enumerate(((20, 5), (10, 10))):
            for col, method in enumerate(('eom', 'leaf')):
                field = f'mcs{size}_ms{samples}_{method}'
                labels = assignments[field].to_numpy()
                noise = labels < 0
                ax = axes[row, col]
                ax.scatter(assignments.umap_1[noise], assignments.umap_2[noise], color='#d1d5db', s=1, alpha=.6)
                ax.scatter(assignments.umap_1[~noise], assignments.umap_2[~noise], c=labels[~noise], cmap='tab20',
                           s=2, linewidths=0, alpha=.9)
                groups = np.unique(labels[~noise])
                ax.set(title=f'min_cluster_size={size}, min_samples={samples} · {method.upper()}\n'
                       f'{len(groups)} groups · {noise.mean():.1%} noise', xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
                ax.spines[['top', 'right']].set_visible(False)
                for group in groups:
                    chosen = assignments[labels == group]
                    composition.append(dict(setting=field, cluster=group, points=len(chosen),
                        fraction_all_points=len(chosen)/len(assignments), neurons=chosen.unit_id.nunique(),
                        trials=chosen.stored_trial_index.nunique()))
        fig.suptitle('Joint-space HDBSCAN · Smaller-group controls\nFull 256D fit; existing UMAP display; gray = noise', fontsize=15)
        fig.savefig(output / 'hdbscan_smaller_groups.png', dpi=cfg.plot_dpi)
        plt.close(fig)
        pd.DataFrame(composition).to_csv(output / 'hdbscan/smaller_group_composition.csv', index=False)
        page = output / 'index.html'
        page.write_text(page.read_text() + '<h2>Joint-space smaller-group and single-cluster controls</h2>'
                        '<p>Same 15,900 points and full 256D features. These exploratory settings check whether the initial minimum sizes missed smaller groups.</p>'
                        '<img src="hdbscan_smaller_groups.png" alt="Joint-space smaller density groups">'
                        + extra.round(4).to_html(index=False)
                        + '<p><a href="hdbscan/smaller_group_composition.csv">Group sizes and neuron coverage</a></p>')
    print(summary[columns].round(4).to_string(index=False), flush=True)
    print(stability.to_string(index=False), flush=True)
    print(f'Completed gallery: {output / "index.html"}', flush=True)
