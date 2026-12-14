"""Observed response means and a matched two-cluster hierarchical comparison."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.latent_map_plots import PALETTES


COLORS = ['#B63B8F', '#E87500']
WARD_COLORS = COLORS + ['#0072B2', '#009E73', '#CC79A7', '#7C6D1F', '#56B4E9', '#555555']


def summarize_ward_cut(cfg, count):
    """Summarize observed responses and behavior using an existing Ward partition."""
    source = Path(cfg.source)
    output = Path(cfg.output) / f'unit_{cfg.unit_id}_cluster_comparison'
    assignments = pd.read_csv(output / 'ward_cluster_counts_assignments.csv')
    column = f'ward_k{count}'
    if column not in assignments or not 2 <= count <= len(WARD_COLORS):
        raise ValueError('Requested Ward cut is not available in the saved assignments')
    if assignments.stored_trial_index.duplicated().any() or not assignments.unit_id.eq(cfg.unit_id).all():
        raise ValueError('Expected unique trials for the requested neuron')
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    settings = OmegaConf.load(output / 'config.yaml')
    if settings.checkpoint_epoch != checkpoint['epoch']:
        raise ValueError('Saved clusters and checkpoint differ')
    directory = source / 'recordings' / checkpoint['recording']
    trials = pd.read_csv(directory / 'trials.csv')
    units = pd.read_csv(directory / 'units.csv')
    indices = np.flatnonzero(units.id.eq(cfg.unit_id))
    if len(indices) != 1 or set(assignments.stored_trial_index) != set(trials.stored_trial_index):
        raise ValueError('Neuron or trial identity mismatch')
    neuron = int(indices[0])
    unit = units.iloc[neuron]
    trials['cache_row'] = np.arange(len(trials))
    table = assignments.merge(trials[['stored_trial_index', 'condition', 'cache_row']],
                              on='stored_trial_index', validate='one_to_one', how='left', sort=False)
    if not table.condition.isin(PALETTES['condition']).all():
        raise ValueError('Unexpected trial choice/outcome')
    labels = table[column].to_numpy(int)
    np.testing.assert_array_equal(np.unique(labels), np.arange(1, count + 1))
    data = checkpoint['config']['data']
    if (data['response_start_s'], data['response_stop_s'], data['response_bin_s']) != (-.5, 3, .1):
        raise ValueError('Expected 100-ms bins over the original response window')
    factor = round(data['response_bin_s'] / data['bin_size_s'])
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as saved:
        counts = saved['counts'][table.cache_row.to_numpy(), neuron].reshape(len(table), -1, factor).sum(-1)
    rates = counts / data['response_bin_s']
    times = data['response_start_s'] + (np.arange(rates.shape[1]) + .5) * data['response_bin_s']
    title = f'Unit {cfg.unit_id} · {unit.ccf_acronym} · {unit.label} · Ward {count} clusters'
    rate_limit = max(rates[labels == c].mean(axis=0).max() for c in range(1, count + 1)) * 1.08
    fig, axes = plt.subplots(int(np.ceil(count / 3)), 3, figsize=(15, 7.8), sharex=True, sharey=True, squeeze=False)
    rows = []
    for cluster, ax in enumerate(axes.flat, 1):
        if cluster > count:
            ax.set_visible(False)
            continue
        selected = rates[labels == cluster]
        mean = selected.mean(axis=0)
        ax.plot(times, rates.mean(axis=0), color='#888888', ls='--', lw=1.3, label='All trials')
        ax.plot(times, mean, color=WARD_COLORS[cluster - 1], lw=2.2, label='Cluster mean')
        ax.axvline(0, color='#368e41', ls=':', lw=1)
        ax.set(title=f'Cluster {cluster} · {len(selected)} trials', xlim=(-.5, 3), ylim=(0, max(1, rate_limit)),
               xlabel='Time from lick-bout onset (s)', ylabel='Observed firing rate (Hz)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
        rows.extend(dict(cluster=cluster, trials=len(selected), time_s=float(t), mean_rate_hz=float(v))
                    for t, v in zip(times, mean))
    fig.suptitle(title + '\nWithin-cluster average observed response', fontsize=17)
    fig.text(.5, .02, f'Checkpoint {checkpoint["epoch"]} · Saved assignments unchanged · '
             'Raw observed 100-ms counts / 0.1 s · Equal trial weights · No smoothing\n'
             'Shared axes; dashed gray curve is the mean across all trials. Colors match the corresponding Ward UMAP.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, .91), h_pad=2)
    fig.savefig(output / f'ward_k{count}_average_responses.png', dpi=cfg.dpi)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / f'ward_k{count}_average_responses.csv', index=False)

    table['choice'] = table.condition.str.split('_').str[0].str.title()
    table['outcome'] = table.condition.str.split('_').str[1].str.title()
    groups = [(f'Cluster {c}', table[labels == c]) for c in range(1, count + 1)] + [('All trials', table)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 7.5), gridspec_kw={'width_ratios': [1, 1, 1.4]})
    rows = []
    for ax, field, heading in zip(axes, ['outcome', 'choice', 'condition'], ['Outcome', 'Choice', 'Choice × outcome']):
        left = np.zeros(len(groups))
        for category, color in PALETTES[field].items():
            numbers = np.array([group[field].eq(category).sum() for _, group in groups])
            sizes = np.array([len(group) for _, group in groups])
            percentages = numbers / sizes * 100
            ax.barh(np.arange(len(groups)), percentages, left=left, height=.68, color=color,
                    label=category.replace('_', ' · ').title())
            for y, ((name, _), number, size, percent) in enumerate(zip(groups, numbers, sizes, percentages)):
                rows.append(dict(group=name, distribution=field, category=category,
                                 trials=int(number), total_trials=int(size), percent=float(percent)))
                if percent >= 12:
                    ax.text(left[y] + percent / 2, y, f'{percent:.1f}%\n(n={number})',
                            ha='center', va='center', color='white', fontsize=9, fontweight='bold')
                elif number:
                    ax.text(left[y] + percent / 2, y, str(number), ha='center', va='center', color='white', fontsize=8)
            left += percentages
        np.testing.assert_allclose(left, 100)
        ax.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel='Percentage within group',
               yticks=np.arange(len(groups)), yticklabels=[f'{name} (n={len(group)})' for name, group in groups])
        ax.invert_yaxis()
        ax.axhline(count - .5, color='#aaaaaa', ls='--', lw=1)
        ax.set_title(heading, pad=53)
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False, fontsize=9)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        for tick, color in zip(ax.get_yticklabels(), WARD_COLORS[:count]):
            tick.set_color(color)
    fig.suptitle(title + '\nTrial outcome and choice composition', fontsize=17)
    fig.text(.5, .025, 'Each bar sums to 100%. All trials provides the overall task mix. '
             'Small segments show counts only; cluster labels match the saved UMAP.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .86), w_pad=2)
    fig.savefig(output / f'ward_k{count}_choice_outcome_distribution.png', dpi=cfg.dpi)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / f'ward_k{count}_choice_outcome_distribution.csv', index=False)
    print(pd.crosstab(table[column], table.condition).to_string(), flush=True)
    print(output.resolve(), flush=True)


def plot_composition(cfg):
    """Within-cluster choice/outcome proportions with the full population as reference."""
    output = Path(cfg.output) / f'unit_{cfg.unit_id}_cluster_comparison'
    table = pd.read_csv(output / 'trial_assignments.csv')
    if table.stored_trial_index.duplicated().any() or not table.unit_id.eq(cfg.unit_id).all():
        raise ValueError('Expected unique trial assignments for the requested neuron')
    if not table.condition.isin(PALETTES['condition']).all():
        raise ValueError('Unknown choice/outcome condition')
    table['choice'] = table.condition.str.split('_').str[0].str.title()
    table['outcome'] = table.condition.str.split('_').str[1].str.title()
    methods = [('Original k-means', 'kmeans_cluster'), ('Ward hierarchical', 'hierarchical_cluster')]
    panels = [('choice', 'Choice'), ('outcome', 'Outcome'), ('condition', 'Choice × outcome')]
    fig, axes = plt.subplots(2, 3, figsize=(17, 8), gridspec_kw={'width_ratios': [1, 1, 1.5]})
    rows = []
    for row, (method, column) in enumerate(methods):
        if set(table[column]) != {1, 2}:
            raise ValueError('Expected exactly two saved clusters')
        groups = [('Cluster 1', table[table[column].eq(1)]),
                  ('Cluster 2', table[table[column].eq(2)]), ('All trials', table)]
        for ax, (field, title) in zip(axes[row], panels):
            left = np.zeros(3)
            for category, color in PALETTES[field].items():
                counts = np.array([group[field].eq(category).sum() for _, group in groups])
                sizes = np.array([len(group) for _, group in groups])
                percentages = counts / sizes * 100
                label = category.replace('_', ' · ').title() if field == 'condition' else category
                ax.barh(range(3), percentages, left=left, color=color, height=.62, label=label)
                for y, ((group_name, _), count, size, percent) in enumerate(zip(groups, counts, sizes, percentages)):
                    rows.append(dict(method=method, group=group_name, distribution=field, category=category,
                                     trials=int(count), total_trials=int(size), percent=float(percent)))
                    if percent >= 6:
                        ax.text(left[y] + percent / 2, y, f'{percent:.1f}%\n(n={count})',
                                ha='center', va='center', fontsize=9, color='white', fontweight='bold')
                    elif count:
                        ax.text(left[y] + percent / 2, y, str(count), ha='center', va='center',
                                fontsize=8, color='white', fontweight='bold')
                left += percentages
            np.testing.assert_allclose(left, 100)
            ax.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel='Percentage within group',
                   yticks=range(3), yticklabels=[f'{name}\n(n={len(group)})' for name, group in groups])
            ax.invert_yaxis()
            ax.axhline(1.5, color='#bbbbbb', lw=.8, ls='--')
            ax.set_title(f'{method} · {title}', pad=48, fontsize=12)
            ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False, fontsize=9)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.tick_params(axis='y', length=0)
    settings = OmegaConf.load(output / 'config.yaml')
    fig.suptitle(f'Unit {cfg.unit_id} · Choice and outcome composition of the two clusters', fontsize=17)
    fig.text(.5, .02, f'Epoch {settings.checkpoint_epoch} · {len(table)} trials · Existing cluster assignments unchanged\n'
             'Each bar sums to 100%. All trials shows the overall task mix; counts below 6% are shown without percentages.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, .95), h_pad=3, w_pad=2)
    path = output / 'cluster_choice_outcome_distribution.png'
    fig.savefig(path, dpi=cfg.dpi)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / 'cluster_choice_outcome_distribution.csv', index=False)
    print(path.resolve(), flush=True)


def response_variance_explained(rates, labels):
    """Descriptive fraction of total curve variance explained by cluster means."""
    reference = np.sum((rates - rates.mean(axis=0)) ** 2)
    error = sum(np.sum((rates[labels == c] - rates[labels == c].mean(axis=0)) ** 2)
                for c in np.unique(labels))
    return float(1 - error / reference) if reference > 0 else np.nan


def plot_means(rates, labels_by_method, times, unit, epoch, output, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
    rows = []
    for ax, (method, labels) in zip(axes, labels_by_method.items()):
        for cluster, color in enumerate(COLORS):
            selected = rates[labels == cluster]
            curve = selected.mean(axis=0)
            ax.plot(times, curve, color=color, lw=2.2,
                    label=f'Cluster {cluster + 1} ({len(selected)} trials)')
            rows.extend(dict(method=method, cluster=cluster + 1, trials=len(selected),
                             time_s=float(t), mean_rate_hz=float(r)) for t, r in zip(times, curve))
        ax.axvline(0, color='#368e41', lw=1, ls='--')
        ax.set(title=method, xlabel='Time from lick-bout onset (s)', xlim=(-.5, 3), ylim=(0, None))
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False)
    axes[0].set_ylabel('Mean observed firing rate (Hz)')
    fig.suptitle(f'Unit {cfg.unit_id} · {unit.ccf_acronym} · {unit.label} · Average response by cluster', fontsize=15)
    fig.text(.5, .02, f'Epoch {epoch} · Observed 100-ms counts / 0.1 s · Equal trial weights · No smoothing\n'
             'Two clusters for both methods; hierarchical colors matched to the original clusters by largest overlap.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, .93))
    fig.savefig(output / 'cluster_average_responses.png', dpi=cfg.dpi)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / 'cluster_average_responses.csv', index=False)


def plot_hierarchy(tree, labels, coordinates, counts, unit, epoch, output, cfg):
    total = len(labels)
    memberships = list(labels)
    for left, right, _, _ in tree:
        a, b = memberships[int(left)], memberships[int(right)]
        memberships.append(a if a == b else -1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 7.3))
    fig.subplots_adjust(left=.05, right=.98, bottom=.24, top=.82, wspace=.27)
    for cluster, color in enumerate(COLORS):
        selected = labels == cluster
        axes[0].scatter(coordinates.loc[selected, 'umap1'], coordinates.loc[selected, 'umap2'],
                        color=color, s=22, alpha=.9, edgecolors='white', linewidths=.25,
                        label=f'Cluster {cluster + 1} ({selected.sum()} trials)')
    axes[0].set(title='Same UMAP · hierarchical cluster colors', xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    axes[0].legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.14))
    tree_display = dendrogram(tree, orientation='left', no_labels=True, ax=axes[1],
        link_color_func=lambda node: COLORS[memberships[node]] if memberships[node] >= 0 else '#777777')
    axes[1].invert_yaxis()
    threshold = (tree[-1, 2] + tree[-2, 2]) / 2
    axes[1].axvline(threshold, color='#333333', ls='--', lw=1)
    axes[1].set(title='Ward hierarchy · cut into 2 clusters', xlabel='Ward linkage distance',
                ylabel='Trials in dendrogram order', yticks=[])
    leaves = np.asarray(tree_display['leaves'])
    red = LinearSegmentedColormap.from_list('activity', ['#ffffff', '#fee0d2', '#fc9272', '#de2d26', '#a50f15'])
    image = axes[2].imshow(np.log1p(counts[leaves]), cmap=red, vmin=0, vmax=np.log1p(max(1, counts.max())),
        interpolation='nearest', aspect='auto', extent=(-.5, 3, total + .5, .5))
    axes[2].axvline(0, color='#368e41', lw=1)
    boundaries = np.flatnonzero(np.diff(labels[leaves])) + 1
    for boundary in boundaries:
        axes[2].axhline(boundary + .5, color='#333333', lw=1)
    axes[2].set(title='Observed activity · same dendrogram order', xlabel='Time from lick-bout onset (s)',
                ylabel='Trial rank in dendrogram', yticks=[1, 100, 200, 300, 400, total])
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    position = axes[2].get_position()
    color_axis = fig.add_axes([position.x0 + .02, .12, position.width - .04, .025])
    bar = fig.colorbar(image, cax=color_axis, orientation='horizontal')
    ticks = np.array([0, 1, 2, 5, 10, 15, 20, 30, 50])
    ticks = ticks[ticks <= max(1, counts.max())]
    bar.set_ticks(np.log1p(ticks), labels=[str(v) for v in ticks])
    bar.set_label('Spikes per 100-ms bin (log colors)')
    fig.suptitle(f'Unit {cfg.unit_id} · {unit.ccf_acronym} · {unit.label}\nWard hierarchical clustering · Epoch {epoch}', fontsize=17)
    fig.text(.5, .025, 'Clustering uses normalized 256D latent vectors, not UMAP positions. '
             'Matrix replaced by dendrogram; activity rows follow its leaf order, not chronology.', ha='center', fontsize=10)
    fig.savefig(output / 'hierarchical_cluster_overview.png', dpi=cfg.dpi)
    plt.close(fig)
    return leaves


def plot_ward_cuts(tree, normalized, coordinates, two_labels, cluster_counts, unit, epoch, output, cfg):
    """Compare cuts of one hierarchy while preserving the saved UMAP coordinates."""
    palette = WARD_COLORS
    columns = 3
    rows = int(np.ceil((len(cluster_counts) + 1) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(17, rows * 5.5), squeeze=False)
    assignments = coordinates[['unit_id', 'stored_trial_index', 'umap1', 'umap2']].copy()
    metrics = []
    for ax, count in zip(axes.flat, cluster_counts):
        labels = cut_tree(tree, n_clusters=count).ravel()
        if count == 2:
            labels = two_labels
        else:
            # Numbers are display labels only; they do not imply correspondence across cuts.
            order = sorted(range(count), key=lambda c: np.median(np.flatnonzero(labels == c)))
            labels = np.argsort(order)[labels]
        sizes = np.bincount(labels, minlength=count)
        score = silhouette_score(normalized, labels, metric='euclidean')
        assignments[f'ward_k{count}'] = labels + 1
        metrics.extend(dict(clusters=count, cluster=c + 1, trials=int(size),
                            euclidean_silhouette=float(score)) for c, size in enumerate(sizes))
        for cluster, size in enumerate(sizes):
            selected = labels == cluster
            ax.scatter(coordinates.loc[selected, 'umap1'], coordinates.loc[selected, 'umap2'],
                       color=palette[cluster], s=22, alpha=.9, edgecolors='white', linewidths=.25,
                       label=f'{cluster + 1}: {size} trials')
        ax.set(title=f'Ward · {count} clusters · silhouette {score:.3f}',
               xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.10), ncol=3, frameon=False, fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    ax = list(axes.flat)[len(cluster_counts)]
    dendrogram(tree, truncate_mode='lastp', p=12, show_leaf_counts=True, ax=ax,
               link_color_func=lambda node: '#666666')
    ax.set(title='Ward hierarchy · final 12 branches', ylabel='Ward linkage distance',
           xlabel='Collapsed branches (numbers show trial counts)')
    ax.spines[['top', 'right']].set_visible(False)
    for ax in list(axes.flat)[len(cluster_counts) + 1:]:
        ax.set_visible(False)
    fig.suptitle(f'Unit {cfg.unit_id} · {unit.ccf_acronym} · {unit.label}\n'
                 f'Ward hierarchical clustering · {len(coordinates)} trials · Checkpoint {epoch}', fontsize=18)
    fig.text(.5, .025, 'Identical saved UMAP in every panel. Ward uses Euclidean distance on L2-normalized 256D latents.\n'
             'Each panel is a cut of the same tree; cluster numbers/colors are local to each panel. '
             'Silhouette is descriptive, not proof of a true cluster count.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .93), h_pad=4, w_pad=2)
    fig.savefig(output / 'ward_cluster_counts_umap.png', dpi=cfg.dpi)
    plt.close(fig)
    assignments.to_csv(output / 'ward_cluster_counts_assignments.csv', index=False)
    pd.DataFrame(metrics).to_csv(output / 'ward_cluster_counts_metrics.csv', index=False)


def run(cfg, cluster_counts=None):
    source, projections = Path(cfg.source), Path(cfg.output)
    output = projections / f'unit_{cfg.unit_id}_cluster_comparison'
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(cfg.cpu_threads)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    units, original_trials = pd.read_csv(directory / 'units.csv'), pd.read_csv(directory / 'trials.csv')
    indices = np.flatnonzero(units.id.eq(cfg.unit_id))
    if len(indices) != 1:
        raise ValueError('Expected exactly one requested neuron')
    neuron = int(indices[0])
    static, states = assemble_latents(source, checkpoint, original_trials, units)
    joint, _ = decoder_features(checkpoint, static, states, cfg)
    order = np.argsort(original_trials.onset_s.to_numpy(), kind='stable')
    trials = original_trials.iloc[order].reset_index(drop=True)
    if cluster_counts is not None:
        cluster_counts = sorted(set(cluster_counts))
        if not cluster_counts or any(k < 2 or k > min(8, len(trials) - 1) for k in cluster_counts):
            raise ValueError('Requested Ward cluster counts must be between 2 and 8 and below the trial count')
    vectors = joint[order, neuron].astype(float)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError('Invalid latent vectors')
    normalized = vectors / norms[:, None]
    coordinates = pd.read_csv(projections / f'unit_{cfg.unit_id}_cluster_assignments.csv')
    settings = OmegaConf.load(projections / f'unit_{cfg.unit_id}_cluster_settings.yaml')
    if settings.checkpoint_epoch != checkpoint['epoch'] or not coordinates.unit_id.eq(cfg.unit_id).all():
        raise ValueError('Existing clusters refer to a different checkpoint or neuron')
    np.testing.assert_array_equal(coordinates.stored_trial_index, trials.stored_trial_index)
    original = coordinates.cluster.to_numpy(int) - 1
    np.testing.assert_array_equal(np.unique(original), [0, 1])
    tree = linkage(normalized, method='ward', optimal_ordering=True)
    hierarchical = cut_tree(tree, n_clusters=2).ravel()
    if np.sum(hierarchical == original) < np.sum(1 - hierarchical == original):
        hierarchical = 1 - hierarchical
    data = checkpoint['config']['data']
    if data['response_start_s'] != -.5 or data['response_stop_s'] != 3 or data['response_bin_s'] != .1:
        raise ValueError('Expected original 100-ms response window')
    factor = round(data['response_bin_s'] / data['bin_size_s'])
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as saved:
        counts = saved['counts'][order, neuron].reshape(len(trials), -1, factor).sum(-1).astype(float)
    rates = counts / data['response_bin_s']
    times = data['response_start_s'] + (np.arange(counts.shape[1]) + .5) * data['response_bin_s']
    labels_by_method = {'Original k-means': original, 'Ward hierarchical': hierarchical}
    metrics = []
    for method, labels in labels_by_method.items():
        metrics.append(dict(method=method, cluster_1_trials=int((labels == 0).sum()),
            cluster_2_trials=int((labels == 1).sum()), cosine_silhouette=silhouette_score(normalized, labels, metric='cosine'),
            observed_response_variance_explained=response_variance_explained(rates, labels),
            mean_centered_shape_variance_explained=response_variance_explained(rates - rates.mean(axis=1, keepdims=True), labels)))
    output.mkdir()
    plot_means(rates, labels_by_method, times, units.iloc[neuron], checkpoint['epoch'], output, cfg)
    leaves = plot_hierarchy(tree, hierarchical, coordinates, counts, units.iloc[neuron], checkpoint['epoch'], output, cfg)
    if cluster_counts:
        plot_ward_cuts(tree, normalized, coordinates, hierarchical, cluster_counts,
                       units.iloc[neuron], checkpoint['epoch'], output, cfg)
    table = trials[['stored_trial_index', 'onset_s', 'condition', 'split']].copy()
    table.insert(0, 'unit_id', int(cfg.unit_id))
    table['kmeans_cluster'], table['hierarchical_cluster'] = original + 1, hierarchical + 1
    table['dendrogram_rank'] = np.argsort(leaves) + 1
    table.to_csv(output / 'trial_assignments.csv', index=False)
    pd.DataFrame(metrics).to_csv(output / 'comparison_metrics.csv', index=False)
    settings = OmegaConf.create(dict(source=str(source), unit_id=int(cfg.unit_id), checkpoint_epoch=int(checkpoint['epoch']),
        original_clustering='Existing saved K=2 k-means assignments, unchanged.',
        hierarchical_clustering='Ward linkage on L2-normalized 256D joint vectors; cut at K=2. Optimal leaf ordering only affects display.',
        responses='Arithmetic mean observed 100-ms counts divided by 0.1 s; no smoothing; equal trial weights.',
        metrics='Descriptive, in-sample. Both silhouette scores use cosine distance. Response variance explained compares cluster means with one overall mean curve. Mean-centered shape score first subtracts each trial mean across time. No independent generalization claim.',
        changed_assignments=int((original != hierarchical).sum()), adjusted_rand_index=float(adjusted_rand_score(original, hierarchical))))
    OmegaConf.save(settings, output / 'config.yaml')
    if cluster_counts:
        settings.ward_cluster_counts = cluster_counts
        settings.ward_cluster_count_metrics = 'Euclidean silhouette on normalized 256D latents; descriptive only.'
        OmegaConf.save(settings, output / 'config.yaml')
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)
    print(f'Changed assignments: {settings.changed_assignments}/{len(trials)}; adjusted Rand index: {settings.adjusted_rand_index:.3f}', flush=True)
    print(output.resolve(), flush=True)
