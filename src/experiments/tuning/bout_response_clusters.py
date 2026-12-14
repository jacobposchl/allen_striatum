"""Explore hierarchy cuts without using task labels to select the partition."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree, leaves_list
from sklearn.metrics import silhouette_score

from src.data.io import resolve
from src.experiments.tuning.bout_response_maps import load_responses


def plot_cluster_grid(cfg):
    """Show each hierarchy cut as a column, with shared axes for its templates."""
    points, _, curves = load_responses(cfg)
    output = resolve(cfg.output)
    previous = pd.read_csv(output / 'normalized_coordinates.csv')
    pd.testing.assert_frame_equal(points[['unit_id', 'condition']], previous[['unit_id', 'condition']])
    hierarchy = pd.read_csv(output / 'normalized_hierarchical_linkage.csv').to_numpy()
    leaf_order = leaves_list(hierarchy)
    response_cfg = OmegaConf.load(resolve(cfg.response_config))
    with np.load(resolve(response_cfg.output) / 'cache/bout_onset_trial_psth.npz') as cached:
        times = cached['offsets_s']
    ks = list(range(int(cfg.cluster_min), int(cfg.cluster_max) + 1))
    templates = []
    for k in ks:
        labels = cut_tree(hierarchy, n_clusters=k).ravel()
        ordered_labels = list(dict.fromkeys(labels[leaf_order]))
        assert len(ordered_labels) == k
        for row, label in enumerate(ordered_labels):
            member = labels == label
            templates.append(dict(k=k, row=row, count=int(member.sum()),
                                  neurons=points.loc[member, 'unit_id'].nunique(),
                                  mean=curves[member].mean(axis=0),
                                  sd=curves[member].std(axis=0)))
    limit = max(np.max(np.abs(item['mean']) + item['sd']) for item in templates) * 1.05
    fig, axes = plt.subplots(max(ks), len(ks), figsize=(25, 21), sharex=True, sharey=True)
    for col, k in enumerate(ks):
        for row in range(max(ks)):
            ax = axes[row, col]
            if row >= k:
                ax.set_axis_off()
                continue
            item = next(item for item in templates if item['k'] == k and item['row'] == row)
            ax.fill_between(times, item['mean'] - item['sd'], item['mean'] + item['sd'],
                            color='#397e9c', alpha=.2)
            ax.plot(times, item['mean'], color='#235b78', lw=1.5)
            ax.axhline(0, color='#999999', lw=.6)
            ax.axvline(0, color='#666666', lw=.8, ls='--')
            ax.text(.97, .94, f"C{row+1} · n={item['count']}", transform=ax.transAxes,
                    ha='right', va='top', fontsize=10)
            ax.set(xlim=(-.5, 3), ylim=(-limit, limit), xticks=[0, 1, 2, 3])
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=9)
            # Label the lowest occupied panel in each column.
            ax.tick_params(labelbottom=row == k-1, labelleft=col == 0)
            if row == 0:
                ax.set_title(f'K = {k}', fontsize=17, pad=12)
    fig.suptitle('December 10 · Cluster-average response shapes', fontsize=28, y=.987)
    fig.text(.5, .962, 'Normalized baseline-subtracted responses · Line: mean · Shading: ±1 SD · '
             'n = neuron–condition responses · Shared axis scales', ha='center', fontsize=14)
    fig.supxlabel('Time from licking-bout onset (s)', fontsize=20, y=.015)
    fig.supylabel('Normalized Δ firing rate', fontsize=20, x=.012)
    fig.subplots_adjust(left=.05, right=.985, top=.925, bottom=.055, wspace=.16, hspace=.22)
    path = output / 'normalized_cluster_shapes_k2_to_k10.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    table = []
    for item in templates:
        table.extend(dict(clusters=item['k'], cluster=item['row']+1, responses=item['count'],
                          distinct_neurons=item['neurons'], time_s=t, mean_normalized_delta=m,
                          sd_normalized_delta=s) for t, m, s in zip(times, item['mean'], item['sd']))
    pd.DataFrame(table).to_csv(output / 'normalized_cluster_shapes_k2_to_k10.csv', index=False)
    print(f'Saved {path}; {len(templates)} cluster templates; shared y limits ±{limit:.3f}', flush=True)


def run(cfg):
    points, _, curves = load_responses(cfg)
    output = resolve(cfg.output)
    previous = pd.read_csv(output / 'normalized_coordinates.csv')
    pd.testing.assert_frame_equal(points[['unit_id', 'condition']], previous[['unit_id', 'condition']])
    hierarchy = pd.read_csv(output / 'normalized_hierarchical_linkage.csv').to_numpy()
    similarity = np.clip(curves @ curves.T, -1, 1)
    distance = np.clip(1 - similarity, 0, 2)
    np.fill_diagonal(distance, 0)
    scores = []
    for k in range(int(cfg.cluster_min), int(cfg.cluster_max) + 1):
        labels = cut_tree(hierarchy, n_clusters=k).ravel()
        scores.append(dict(clusters=k, silhouette=silhouette_score(distance, labels, metric='precomputed'),
                           smallest_cluster=np.bincount(labels).min()))
    scores = pd.DataFrame(scores)
    scores.to_csv(output / 'hierarchy_cut_scores.csv', index=False)
    best = scores.loc[scores.silhouette.idxmax()]
    k = int(best.clusters)
    labels = cut_tree(hierarchy, n_clusters=k).ravel()
    order = leaves_list(hierarchy)
    mapping = {old: new + 1 for new, old in enumerate(dict.fromkeys(labels[order]))}
    labels = np.array([mapping[label] for label in labels])
    points['cluster'] = labels
    points.to_csv(output / 'normalized_response_cluster_membership.csv', index=False)
    conditions = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
    counts = pd.crosstab(points.cluster, points.condition).reindex(columns=conditions, fill_value=0)
    assert counts.to_numpy().sum() == len(points)
    counts.to_csv(output / 'normalized_response_cluster_condition_counts.csv')
    response_cfg = OmegaConf.load(resolve(cfg.response_config))
    with np.load(resolve(response_cfg.output) / 'cache/bout_onset_trial_psth.npz') as cached:
        times = cached['offsets_s']
    colors = ['#db4c97', '#8054bd', '#ed8d22', '#139d7c']
    fig, axes = plt.subplots(k, 2, figsize=(13, 3.5*k + 1.4), squeeze=False,
                             gridspec_kw={'width_ratios': [1.5, 1]})
    ymax = 0
    summaries = []
    for cluster in range(1, k + 1):
        selected = labels == cluster
        mean, std = curves[selected].mean(axis=0), curves[selected].std(axis=0)
        ymax = max(ymax, np.max(np.abs(mean) + std))
        n_neurons = points.loc[selected, 'unit_id'].nunique()
        ax, count_ax = axes[cluster - 1]
        ax.fill_between(times, mean - std, mean + std, color='#397e9c', alpha=.2,
                        label='±1 SD across responses')
        ax.plot(times, mean, color='#235b78', lw=2.3, label='Mean response')
        ax.axhline(0, color='#888888', lw=.8)
        ax.axvline(0, color='#555555', lw=1.2, ls='--')
        ax.set_title(f'C{cluster} · {selected.sum()} responses · {n_neurons} distinct neurons', fontsize=13)
        ax.set(xlim=(-.5, 3), ylabel='Normalized ΔFR', xlabel='Time from licking-bout onset (s)')
        if cluster == 1:
            ax.legend(fontsize=9, loc='upper right', frameon=False)
        values = counts.loc[cluster].to_numpy()
        bars = count_ax.bar(np.arange(4), values, color=colors, width=.65)
        count_ax.bar_label(bars, labels=[str(v) for v in values], padding=4, fontsize=12)
        count_ax.set(xticks=np.arange(4), xticklabels=['Left\nreward', 'Right\nreward',
                                                     'Left\nomission', 'Right\nomission'],
                     ylabel='Neuron–condition responses', title=f'C{cluster} · Trial-category counts',
                     ylim=(0, counts.to_numpy().max()*1.2 + 1))
        for axis in [ax, count_ax]:
            axis.spines[['top', 'right']].set_visible(False)
        summaries.extend(dict(cluster=cluster, time_s=t, mean_normalized_delta=m,
                              sd_normalized_delta=s) for t, m, s in zip(times, mean, std))
    for ax in axes[:, 0]:
        ax.set_ylim(-ymax*1.08, ymax*1.08)
    fig.suptitle('December 10 · Normalized response clusters', fontsize=21, y=.98)
    fig.text(.5, .925, f'{k} clusters · Average linkage / cosine distance · '
             f'Best silhouette among {cfg.cluster_min}–{cfg.cluster_max}: {best.silhouette:.3f}',
             ha='center', fontsize=11)
    fig.subplots_adjust(left=.085, right=.97, bottom=.10, top=.84, hspace=.52, wspace=.30)
    fig.savefig(output / 'normalized_response_cluster_shapes_counts.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(output / 'normalized_response_cluster_mean_shapes.csv', index=False)

    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(similarity[np.ix_(order, order)], cmap='RdBu_r', vmin=-1, vmax=1,
                      interpolation='nearest', extent=[0, len(points), len(points), 0])
    ordered_labels = labels[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(ordered_labels)) + 1, len(points)]
    centers = (boundaries[:-1] + boundaries[1:]) / 2
    for boundary in boundaries[1:-1]:
        ax.axhline(boundary, color='black', lw=1.5)
        ax.axvline(boundary, color='black', lw=1.5)
    ticklabels = [f'C{c} (n={np.sum(labels == c)})' for c in range(1, k + 1)]
    ax.set(xticks=centers, yticks=centers, xticklabels=ticklabels, yticklabels=ticklabels,
           title='Normalized response similarity · Hierarchical clusters')
    fig.colorbar(image, ax=ax, label='Cosine similarity', shrink=.8)
    fig.tight_layout()
    fig.savefig(output / 'normalized_response_similarity_clusters.png', dpi=180)
    plt.close(fig)
    print(f'Selected {k} clusters; silhouette={best.silhouette:.4f}', flush=True)
    print(counts.to_string(), flush=True)
    print(output / 'normalized_response_cluster_shapes_counts.png', flush=True)
