"""Compare hierarchy separation and leave-one-response-out template fidelity."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree
from sklearn.metrics import silhouette_samples

from src.data.io import resolve
from src.experiments.tuning.bout_response_maps import load_responses


def run(cfg):
    points, raw_curves, curves = load_responses(cfg)
    output = resolve(cfg.output)
    previous = pd.read_csv(output / 'normalized_coordinates.csv')
    pd.testing.assert_frame_equal(points[['unit_id', 'condition']], previous[['unit_id', 'condition']])
    hierarchy = pd.read_csv(output / 'normalized_hierarchical_linkage.csv').to_numpy()
    distance = np.clip(1 - curves @ curves.T, 0, 2)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    summaries, details = [], []
    for k in range(int(cfg.cluster_min), int(cfg.cluster_max) + 1):
        labels = cut_tree(hierarchy, n_clusters=k).ravel()
        silhouettes = silhouette_samples(distance, labels, metric='precomputed')
        sizes = np.bincount(labels)
        normalized_prediction = np.full_like(curves, np.nan)
        raw_prediction = np.full_like(raw_curves, np.nan)
        for label in range(k):
            member = labels == label
            if sizes[label] > 1:
                normalized_prediction[member] = (curves[member].sum(axis=0) - curves[member]) / (sizes[label] - 1)
                raw_prediction[member] = (raw_curves[member].sum(axis=0) - raw_curves[member]) / (sizes[label] - 1)
                first = np.flatnonzero(member)[0]
                others = member.copy()
                others[first] = False
                np.testing.assert_allclose(raw_prediction[first], raw_curves[others].mean(axis=0), atol=1e-10)
        observed_centered = raw_curves - raw_curves.mean(axis=1, keepdims=True)
        template_centered = normalized_prediction - normalized_prediction.mean(axis=1, keepdims=True)
        denominator = np.linalg.norm(observed_centered, axis=1) * np.linalg.norm(template_centered, axis=1)
        pearson = np.full(len(curves), np.nan)
        valid_r = np.isfinite(denominator) & (denominator > 1e-12)
        pearson[valid_r] = np.clip(np.sum(observed_centered[valid_r] * template_centered[valid_r], axis=1)
                                  / denominator[valid_r], -1, 1)
        total_ss = np.sum(observed_centered ** 2, axis=1)
        error_ss = np.sum((raw_curves - raw_prediction) ** 2, axis=1)
        r_squared = np.full(len(curves), np.nan)
        valid_r2 = np.isfinite(error_ss) & (total_ss > 1e-12)
        r_squared[valid_r2] = 1 - error_ss[valid_r2] / total_ss[valid_r2]
        summaries.append(dict(clusters=k,
                              mean_silhouette=silhouettes.mean(),
                              sd_silhouette=silhouettes.std(ddof=1),
                              mean_pearson_r=np.nanmean(pearson), sd_pearson_r=np.nanstd(pearson, ddof=1),
                              mean_reconstruction_r2=np.nanmean(r_squared),
                              sd_reconstruction_r2=np.nanstd(r_squared, ddof=1),
                              median_reconstruction_r2=np.nanmedian(r_squared),
                              valid_pearson=int(valid_r.sum()), valid_r2=int(valid_r2.sum()),
                              smallest_cluster=sizes.min(), largest_cluster=sizes.max()))
        detail = points[['unit_id', 'condition']].copy()
        detail['clusters'] = k
        detail['cluster'] = labels + 1
        detail['silhouette'] = silhouettes
        detail['pearson_r'] = pearson
        detail['reconstruction_r2'] = r_squared
        detail['template_other_responses'] = sizes[labels] - 1
        details.append(detail)
    summary = pd.DataFrame(summaries)
    original_scores = pd.read_csv(output / 'hierarchy_cut_scores.csv')
    np.testing.assert_allclose(summary.mean_silhouette, original_scores.silhouette, atol=1e-12)
    summary.to_csv(output / 'cluster_fidelity_summary.csv', index=False)
    pd.concat(details, ignore_index=True).to_csv(output / 'cluster_fidelity_per_response.csv', index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharex=True)
    settings = [
        ('mean_silhouette', 'sd_silhouette', '#8154ad',
         'Silhouette', 'Silhouette score'),
        ('mean_pearson_r', 'sd_pearson_r', '#2b7894',
         'Pearson r · Response shape', 'Pearson r'),
        ('mean_reconstruction_r2', 'sd_reconstruction_r2', '#b77429',
         'Reconstruction R² · Baseline-subtracted Hz', 'Reconstruction R²')]
    for ax, (mean_col, sd_col, color, title, ylabel) in zip(axes, settings):
        mean, sd = summary[mean_col].to_numpy(), summary[sd_col].to_numpy()
        ax.fill_between(summary.clusters, mean-sd, mean+sd, color=color, alpha=.16,
                        label='±1 SD across responses')
        ax.plot(summary.clusters, mean, 'o-', color=color, lw=2.2, markersize=6, label='Mean')
        for x, y in zip(summary.clusters, mean):
            ax.annotate(f'{y:.3f}', (x, y), xytext=(0, 9), textcoords='offset points',
                        ha='center', fontsize=9, color=color)
        ax.set(xlabel='Number of clusters', ylabel=ylabel, title=title,
               xticks=summary.clusters, xlim=(summary.clusters.min()-.3, summary.clusters.max()+.3))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.16)
        ax.legend(frameon=False, fontsize=9, loc='upper right')
    for ax in axes:
        ax.axhline(0, color='#888888', lw=.8)
    fig.suptitle('December 10 · Response-cluster tradeoff', fontsize=20, y=.98)
    fig.text(.5, .90, f'{len(points)} neuron–condition responses · r and R² use means excluding the scored response · Fixed hierarchical assignments',
             ha='center', fontsize=11)
    fig.subplots_adjust(left=.055, right=.985, bottom=.14, top=.77, wspace=.30)
    path = output / 'normalized_cluster_silhouette_pearson_r2.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False), flush=True)
    print(path, flush=True)
