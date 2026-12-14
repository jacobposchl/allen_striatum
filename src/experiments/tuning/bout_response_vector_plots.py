"""Plots for cosine response comparisons and independent-trial validation."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, leaves_list, cut_tree

CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
COLORS = ['#cb498c', '#7751b4', '#d78020', '#168966']


def plot_analysis(output, name, points, values, distance, tree, times, scores):
    labels = points.cluster.to_numpy()
    order = leaves_list(tree)
    title = 'Individual neuron–family responses' if name == 'families' else 'Neurons: four concatenated families'
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    image = axes[0].imshow(distance[np.ix_(order, order)], cmap='viridis', vmin=0, vmax=2,
                           interpolation='nearest')
    for boundary in np.flatnonzero(np.diff(labels[order])) + .5:
        axes[0].axvline(boundary, color='white', lw=.7)
        axes[0].axhline(boundary, color='white', lw=.7)
    axes[0].set(title='Cosine distance: hierarchy order', xlabel='Response' if name == 'families' else 'Neuron')
    fig.colorbar(image, ax=axes[0], label='0: same · 1: orthogonal · 2: opposite', fraction=.046)
    for cluster in sorted(points.cluster.unique()):
        part = points.loc[points.cluster.eq(cluster)]
        axes[1].scatter(part.umap_1, part.umap_2, s=20, label=f'C{cluster}: {len(part)}')
    axes[1].set(title='UMAP: colors from original-space clusters', xlabel='UMAP 1', ylabel='UMAP 2')
    axes[1].legend(fontsize=8)
    dendrogram(tree, ax=axes[2], no_labels=True, color_threshold=0, above_threshold_color='#425f79')
    axes[2].set(title='Average-linkage hierarchy', ylabel='Cosine distance')
    fig.suptitle(f'{title} · {len(points)} vectors', fontsize=16)
    fig.tight_layout()
    fig.savefig(output / f'{name}_geometry.png', dpi=160)
    plt.close(fig)

    normalized = values / np.linalg.norm(values, axis=1, keepdims=True)
    k = labels.max()
    ncols = 2 if name == 'families' else 4
    fig, axes = plt.subplots(k, ncols, figsize=(6 * ncols, 2.6 * k), squeeze=False, sharex=True)
    summary = []
    for cluster in range(1, k + 1):
        member = labels == cluster
        if name == 'families':
            curves = normalized[member]
            ax = axes[cluster - 1, 0]
            ax.plot(times, curves.T, color='#a7a7a7', alpha=.15, lw=.6)
            ax.plot(times, curves.mean(axis=0), color='black', lw=2, label='Mean shape')
            for condition, color in zip(CONDITIONS, COLORS):
                selected = member & points.condition.eq(condition).to_numpy()
                if selected.any():
                    ax.plot(times, normalized[selected].mean(axis=0), color=color, lw=1.2,
                            label=f'{condition.replace("_", " ")} ({selected.sum()})')
            ax.set_ylabel(f'C{cluster} · n={member.sum()}\nUnit-length response')
            ax.legend(fontsize=7, loc='upper right')
            curves = values[member]
            axes[cluster - 1, 1].plot(times, curves.mean(axis=0), color='#225f88', label='Mean')
            axes[cluster - 1, 1].plot(times, np.median(curves, axis=0), color='#cf7d23', label='Median')
            axes[cluster - 1, 1].fill_between(times, *np.quantile(curves, [.25, .75], axis=0),
                                            color='#225f88', alpha=.15, label='25–75%')
            axes[cluster - 1, 1].set_ylabel('Rate minus baseline (Hz)')
            axes[cluster - 1, 1].legend(fontsize=8)
            for i, t in enumerate(times):
                summary.append(dict(cluster=cluster, time_s=t, responses=member.sum(),
                                    mean_hz=curves[:, i].mean(), median_hz=np.median(curves[:, i]),
                                    mean_normalized=normalized[member, i].mean()))
        else:
            curves = values[member].reshape(-1, 4, len(times))
            for c, condition in enumerate(CONDITIONS):
                ax = axes[cluster - 1, c]
                ax.fill_between(times, *np.quantile(curves[:, c], [.25, .75], axis=0), color=COLORS[c], alpha=.2)
                ax.plot(times, curves[:, c].mean(axis=0), color=COLORS[c], lw=2, label='Mean')
                ax.plot(times, np.median(curves[:, c], axis=0), color='black', lw=1, ls='--', label='Median')
                ax.set_title(condition.replace('_', ' ') if cluster == 1 else '')
                if c == 0:
                    ax.set_ylabel(f'C{cluster} · n={member.sum()}\nRate minus baseline (Hz)')
                for i, t in enumerate(times):
                    summary.append(dict(cluster=cluster, condition=condition, time_s=t, neurons=member.sum(),
                                        mean_hz=curves[:, c, i].mean(), median_hz=np.median(curves[:, c, i])))
    for ax in axes.flat:
        ax.axhline(0, color='#888', lw=.5)
        ax.axvline(0, color='#888', lw=.6, ls='--')
        ax.set_xlim(times[0] - .05, times[-1] + .05)
    for ax in axes[-1]:
        ax.set_xlabel('Time from lick-bout onset (s)')
    fig.suptitle(f'{title} · K={k} · silhouette={scores.silhouette.max():.3f}', fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(output / f'{name}_cluster_shapes.png', dpi=160)
    plt.close(fig)
    pd.DataFrame(summary).to_csv(output / f'{name}_cluster_shapes.csv', index=False)
    if name == 'families':
        pd.crosstab(points.cluster, points.condition).reindex(columns=CONDITIONS).to_csv(output / 'family_cluster_counts.csv')
        plot_pairs(output, points, normalized, distance, times)


def plot_pairs(output, points, values, distance, times):
    a, b = np.triu_indices(len(points), 1)
    different = points.unit_id.to_numpy()[a] != points.unit_id.to_numpy()[b]
    a, b = a[different], b[different]
    distances = distance[a, b]
    indices = [np.argmin(distances), np.argmin(np.abs(distances - 1)), np.argmax(distances)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    rows = []
    for ax, index, label in zip(axes, indices, ['Most similar', 'Approximately orthogonal', 'Most opposite']):
        i, j = a[index], b[index]
        for row in [i, j]:
            point = points.iloc[row]
            ax.plot(times, values[row], label=f'{point.unit_id}: {point.condition.replace("_", " ")}')
        ax.axhline(0, color='#888', lw=.6)
        ax.axvline(0, color='#888', lw=.6, ls='--')
        ax.set(title=f'{label} · cosine distance={distance[i, j]:.3f}', xlabel='Time from onset (s)')
        ax.legend(fontsize=8)
        rows.append(dict(example=label, first_unit=points.iloc[i].unit_id, first_condition=points.iloc[i].condition,
                         second_unit=points.iloc[j].unit_id, second_condition=points.iloc[j].condition,
                         cosine_distance=distance[i, j]))
    axes[0].set_ylabel('Unit-length rate-minus-baseline vector')
    fig.tight_layout()
    fig.savefig(output / 'cosine_shape_examples.png', dpi=170)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / 'cosine_shape_examples.csv', index=False)


def plot_validation(output, reliability, scores):
    scores = scores.loc[scores.selected_k]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for condition, color in zip(CONDITIONS, COLORS):
        values = reliability.loc[reliability.condition.eq(condition), 'median_split_cosine']
        axes[0].hist(values, bins=np.linspace(-1, 1, 21), histtype='step', color=color,
                     label=condition.replace('_', ' '), lw=1.5)
    axes[0].set(title='Trial-half response reproducibility', xlabel='Same response: median cosine similarity', ylabel='Responses')
    axes[0].legend(fontsize=8)
    for i, name in enumerate(['families', 'joint']):
        subset = scores.loc[scores.representation.eq(name)]
        axes[1].scatter(np.full(len(subset), i), subset.cluster_split_ari, label=name, alpha=.6)
        axes[2].scatter(np.full(len(subset), i), subset.heldout_silhouette, alpha=.6)
    axes[1].set(title='Clustering agreement across trial halves', ylabel='Adjusted Rand index')
    axes[2].set(title='Training-half labels on held-out distances', ylabel='Held-out silhouette')
    for ax in axes[1:]:
        ax.set_xticks([0, 1], ['35-value responses', '140-value neurons'])
        ax.axhline(0, color='#888', lw=.6)
    fig.tight_layout()
    fig.savefig(output / 'trial_split_validation.png', dpi=170)
    plt.close(fig)


def plot_cut_comparison(output, values, tree, times, scores):
    """Inspect finer cuts without declaring the best full-data score definitive."""
    ks = scores.clusters.to_numpy()[:4]
    features = values / np.linalg.norm(values, axis=1, keepdims=True)
    order = leaves_list(tree)
    fig, axes = plt.subplots(max(ks), len(ks), figsize=(4 * len(ks), 2.2 * max(ks)),
                             squeeze=False, sharex=True, sharey=True)
    records = []
    for col, k in enumerate(ks):
        labels = cut_tree(tree, n_clusters=int(k)).ravel()
        for row, label in enumerate(dict.fromkeys(labels[order])):
            curves = features[labels == label]
            ax = axes[row, col]
            ax.fill_between(times, *np.quantile(curves, [.25, .75], axis=0), color='#397e9c', alpha=.2)
            ax.plot(times, curves.mean(axis=0), color='#235b78', lw=1.5)
            ax.axhline(0, color='#888', lw=.5)
            ax.axvline(0, color='#888', lw=.5, ls='--')
            ax.text(.97, .93, f'C{row+1}: n={len(curves)}', transform=ax.transAxes, ha='right', va='top', fontsize=9)
            if row == 0:
                score = scores.loc[scores.clusters.eq(k), 'silhouette'].item()
                ax.set_title(f'K={k} · silhouette={score:.3f}')
            if col == 0:
                ax.set_ylabel('Unit-length response')
            for t, mean in zip(times, curves.mean(axis=0)):
                records.append(dict(clusters=k, cluster=row+1, responses=len(curves), time_s=t, mean_normalized=mean))
        for row in range(k, max(ks)):
            axes[row, col].set_visible(False)
        axes[k-1, col].tick_params(labelbottom=True)
        axes[k-1, col].set_xlabel('Time from onset (s)')
    fig.suptitle('Response shapes across hierarchy cuts · mean and 25–75% interval', fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(output / 'families_hierarchy_cuts.png', dpi=170)
    plt.close(fig)
    pd.DataFrame(records).to_csv(output / 'families_hierarchy_cuts.csv', index=False)
