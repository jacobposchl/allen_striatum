"""Compare observed responses and joint geometry after within-condition averaging."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.neuron_states import fit_states
from src.experiments.reconstruction.neuron_state_gallery import COLORS


CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']


def condition_groups(trials, condition, width):
    """Disjoint chronological groups; retain a final partial group explicitly."""
    indices = np.flatnonzero(trials.condition.eq(condition))
    return [indices[start:start + width] for start in range(0, len(indices), width)]


def plot_preview(output, unit, results, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.patches import Rectangle
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import MaxNLocator

    show_umap = cfg.get('umap') is not None
    single_trial = cfg.trials_per_group == 1
    trial_axis = 'Trials within condition · chronological' if single_trial else 'Trial groups · chronological'
    fig = plt.figure(figsize=(16, 16 if show_umap else 14), layout='constrained')
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, .055])
    maximum = max(result['counts'].max() for result in results)
    rate_norm = Normalize(0, np.log1p(maximum))
    distance_view = cfg.get('metric', 'cosine') == 'euclidean'
    minimum = min(result['similarity'].min() for result in results)
    upper = max(result['similarity'].max() for result in results) if distance_view else 1
    sim_norm = Normalize(minimum, upper)
    matrix_cmap = 'viridis_r' if distance_view else 'viridis'
    matrix_title = 'Joint-latent Euclidean distance' if distance_view else 'Joint-latent similarity'
    curve_max = max(curve.max() for result in results for curve in result['curves'])
    for panel, result in enumerate(results):
        group_grid = grid[panel // 2, panel % 2].subgridspec(2, 2,
            height_ratios=[3, 2.25 if show_umap else 1.25])
        activity = fig.add_subplot(group_grid[0, 0])
        matrix = fig.add_subplot(group_grid[0, 1])
        curves = fig.add_subplot(group_grid[1, 0] if show_umap else group_grid[1, :])
        counts, labels = result['counts'], result['labels']
        n = len(labels)
        activity.imshow(np.log1p(counts), aspect='auto', cmap='Reds', norm=rate_norm,
                        interpolation='nearest', extent=(-.5, 3, n + .5, .5))
        activity.axvline(0, color='#009e73', lw=1)
        title = result['condition'].replace('_', ' · ').title()
        activity.set(title=f'{title}\nObserved activity', xlabel='Time from bout onset (s)',
                     ylabel=trial_axis, xticks=[-.5, 0, 1, 2, 3])
        matrix.imshow(result['similarity'], aspect='auto', cmap=matrix_cmap, norm=sim_norm,
                      interpolation='nearest', extent=(.5, n + .5, n + .5, .5))
        state_title = '1 candidate state' if result['k'] == 1 else f'{result["k"]} candidate states'
        matrix.set(title=f'{state_title}\n{matrix_title}',
                   xlabel=trial_axis)
        ticks = np.unique(np.linspace(1, n, 4).round().astype(int))
        for ax in (activity, matrix):
            ax.set_yticks(ticks)
            ax.tick_params(axis='y', pad=12)
            strip = ax.inset_axes([-.035, 0, .018, 1])
            strip.imshow(labels[:, None] - 1, aspect='auto', interpolation='nearest',
                         cmap=ListedColormap(COLORS), vmin=0, vmax=9)
            strip.set_axis_off()
        matrix.set_xticks(ticks)
        boundaries = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, n]
        for first, last in zip(boundaries[:-1], boundaries[1:]):
            matrix.add_patch(Rectangle((first + .5, first + .5), last - first, last - first,
                fill=False, lw=1, ec=COLORS[labels[first]-1]))
        for state, curve, size in zip(np.unique(labels), result['curves'], result['state_sizes']):
            curves.plot(-.45 + .1*np.arange(35), curve, color=COLORS[state-1],
                        label=f'S{state}: {size} trials', lw=1.7)
        curves.axvline(0, color='#009e73', lw=1)
        curves.set(xlim=(-.5, 3), ylim=(0, curve_max*1.08), xlabel='Time from bout onset (s)',
                   ylabel='Mean spikes / bin')
        curves.legend(frameon=False, fontsize=8, ncol=1 if show_umap else 3, loc='upper right')
        if show_umap:
            curves.set_title('State-averaged observed response', fontsize=11)
            projection = fig.add_subplot(group_grid[1, 1])
            coordinates = result['umap']
            projection.scatter(coordinates[:, 0], coordinates[:, 1],
                c=[COLORS[label-1] for label in labels], s=65, edgecolors='white', linewidths=.5)
            # Sparse chronological labels remain readable when UMAP packs many groups together.
            labeled_groups = np.unique(np.linspace(0, n-1, min(6, n)).round().astype(int))
            for group in labeled_groups:
                x, y = coordinates[group]
                projection.annotate(str(group+1), (x, y), xytext=(4, 5), textcoords='offset points',
                                    fontsize=8, color='#333333')
            projection.margins(.18)
            projection.set(title='UMAP · one dot per trial' if single_trial else 'UMAP · numbered trial groups', xlabel='UMAP 1', ylabel='UMAP 2',
                           xticks=[], yticks=[])
    rate_bar = fig.colorbar(ScalarMappable(norm=rate_norm, cmap='Reds'),
                           cax=fig.add_subplot(grid[2, 0]), orientation='horizontal')
    values = MaxNLocator(nbins=5).tick_values(0, maximum)
    values = values[(values >= 0) & (values <= maximum)]
    rate_bar.set_ticks(np.log1p(values), labels=[f'{v:g}' for v in values])
    rate_bar.set_label('Spikes / 100-ms bin (log colors)' if single_trial else 'Average spikes / 100-ms bin (log colors)')
    matrix_label = 'Euclidean distance · lower = more similar' if distance_view else 'Cosine similarity'
    fig.colorbar(ScalarMappable(norm=sim_norm, cmap=matrix_cmap),
                 cax=fig.add_subplot(grid[2, 1]), orientation='horizontal', label=matrix_label)
    subtitle = ('Individual trials · no trial averaging' if single_trial else
                f'{cfg.trials_per_group}-trial groups within condition · activity and latents averaged')
    if cfg.get('clustering_label'):
        subtitle = f'{cfg.trials_per_group}-trial averages within condition · {cfg.clustering_label}'
    fig.suptitle(f'December 10 · Unit {int(unit.id)} · {unit.ccf_acronym} · {unit.label}\n'
                 f'{subtitle}', fontsize=17)
    fig.savefig(output/f'unit_{int(unit.id)}_condition_states.png', dpi=cfg.dpi)
    plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    metric = cfg.get('metric', 'cosine')
    if metric not in ('cosine', 'euclidean'):
        raise ValueError(f'Unsupported metric: {metric}')
    if cfg.trials_per_group < 1:
        raise ValueError('trials_per_group must be positive')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.cpu_threads)
    threadpool_limits(cfg.cpu_threads)
    checkpoint = load_checkpoint(source/'checkpoint_best.pt')
    directory = source/'recordings'/checkpoint['recording']
    units, trials = pd.read_csv(directory/'units.csv'), pd.read_csv(directory/'trials.csv')
    matching = np.flatnonzero(units.id.eq(cfg.unit_id))
    if len(matching) != 1:
        raise ValueError(f'Expected exactly one unit {cfg.unit_id}')
    unit_index = int(matching[0])
    identities, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identities, states, cfg)
    order = np.argsort(trials.onset_s, kind='stable')
    trials = trials.iloc[order].reset_index(drop=True)
    vectors = joint[order, unit_index]
    with np.load(source/'cache'/f'{checkpoint["recording"]}.npz') as data:
        counts = data['counts'][order, unit_index].reshape(len(trials), 35, 5).sum(-1)
    results, assignment_rows, score_rows, summaries, projection_rows = [], [], [], [], []
    for index, condition in enumerate(CONDITIONS):
        groups = condition_groups(trials, condition, cfg.trials_per_group)
        if len(groups) < 3:
            raise ValueError(f'{condition} needs at least three trial groups')
        group_vectors = np.stack([vectors[group].mean(0) for group in groups])
        group_counts = np.stack([counts[group].mean(0) for group in groups])
        similarity, partitions, k, gap, error, scores, threshold, _ = fit_states(
            group_vectors, cfg.max_states, cfg.gap_references, cfg.seed + index, cfg.device, metric)
        labels = partitions[k-1]
        curves, sizes = [], []
        for state in np.unique(labels):
            rows = np.concatenate([group for group, label in zip(groups, labels) if label == state])
            curves.append(counts[rows].mean(0))
            sizes.append(len(rows))
        for group_index, (group, label) in enumerate(zip(groups, labels), 1):
            for row in group:
                assignment_rows.append(dict(condition=condition, group=group_index,
                    trial=int(trials.iloc[row].stored_trial_index)+1,
                    minute=float(trials.iloc[row].onset_s/60), state=int(label), group_size=len(group)))
        score_rows.extend(dict(condition=condition, k=i+1, silhouette=float(score),
                               null_threshold=threshold) for i, score in enumerate(scores))
        summary = dict(condition=condition, trials=sum(map(len, groups)), groups=len(groups),
                       states=k, silhouette=float(scores[k-1]), null_threshold=threshold)
        summaries.append(summary)
        print(summary, flush=True)
        result = dict(condition=condition, counts=group_counts, similarity=similarity,
                      labels=labels, k=k, curves=curves, state_sizes=sizes)
        if cfg.get('umap') is not None:
            from umap import UMAP
            coordinates = UMAP(n_components=2, metric=metric,
                n_neighbors=min(cfg.umap.neighbors, len(groups)-1), min_dist=cfg.umap.min_dist,
                n_epochs=cfg.umap.epochs, random_state=cfg.seed, n_jobs=1).fit_transform(group_vectors)
            if coordinates.shape != (len(groups), 2) or not np.isfinite(coordinates).all():
                raise ValueError(f'Invalid UMAP projection for {condition}')
            result['umap'] = coordinates
            for group_index, (group, label, point) in enumerate(zip(groups, labels, coordinates), 1):
                projection_rows.append(dict(condition=condition, group=group_index, state=int(label),
                    umap_1=float(point[0]), umap_2=float(point[1]), trials=len(group),
                    first_trial=int(trials.iloc[group[0]].stored_trial_index)+1,
                    last_trial=int(trials.iloc[group[-1]].stored_trial_index)+1))
        results.append(result)
    assignments = pd.DataFrame(assignment_rows)
    if len(assignments) != len(trials) or assignments.trial.duplicated().any():
        raise ValueError('Trial grouping must cover every trial exactly once')
    assignments.to_csv(output/'trial_assignments.csv', index=False)
    pd.DataFrame(score_rows).to_csv(output/'state_scores.csv', index=False)
    pd.DataFrame(summaries).to_csv(output/'summary.csv', index=False)
    if projection_rows:
        pd.DataFrame(projection_rows).to_csv(output/'umap_coordinates.csv', index=False)
    cfg.method = ('Disjoint chronological groups within each choice/outcome category. '
        'Final partial groups retained. Arithmetic means of original joint vectors, then '
        + ('Euclidean distance without normalization or scaling; ' if metric == 'euclidean' else 'cosine similarity; ')
        +
        'observed counts averaged over identical groups. Ward/silhouette candidate-state selection as in '
        'neuron_states.fit_states, refitted independently within each condition. State labels are local '
        'to each condition. State curves average original observed trials, weighting every trial equally. '
        'Full response window, no hidden-bin exclusion. This changes the object from single-trial to '
        'local condition-specific average responses; candidate states are not validated biological states.')
    if cfg.get('umap') is not None:
        cfg.method += (' UMAP fitted independently per condition on the same full-dimensional group-mean '
            'vectors, with the selected metric and no state labels supplied. No PCA preprocessing. '
            'Point colors show existing high-dimensional state assignments; point numbers match '
            'chronological trial groups. UMAP axes are not aligned across conditions.')
    if cfg.trials_per_group == 1:
        cfg.method = ('Individual trials: each group contains exactly one trial, so neither observed '
            'counts nor joint latents are averaged across trials. Cosine/Euclidean selection follows '
            'the configured metric. Ward/silhouette states fitted independently per condition in the '
            'full latent space. Only state response curves average multiple trials. UMAP uses the same '
            'individual-trial vectors and configured metric, without state labels or PCA preprocessing. '
            'Point colors indicate candidate states; numbers are chronological trial ranks within '
            'condition. UMAP axes are not aligned across conditions. Full response window; no hidden-bin exclusion.')
    OmegaConf.save(cfg, output/'config.yaml')
    plot_preview(output, units.iloc[unit_index], results, cfg)
    print(output.resolve(), flush=True)
