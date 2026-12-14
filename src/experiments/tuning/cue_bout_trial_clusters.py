"""Exploratory within-neuron trial clustering from pre-bout and bout firing rates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree, dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

from src.data.io import resolve

OUTCOMES = ['reward', 'omission']
CLUSTER_COLORS = ['#3478b8', '#e69f00', '#169a77', '#b55b9e']


def cluster_trial_shapes(rates, maximum_clusters, minimum_cluster_size):
    """Cosine similarity of two-rate vectors; average-linkage hierarchical cuts.

    Normalization removes multiplicative firing-strength differences. Each point
    is an individual trial. Select the highest-silhouette cut among 2..K whose
    clusters all meet the minimum size. This is descriptive, not a test of states.
    """
    rates = np.asarray(rates, dtype=float)
    if (rates.ndim != 2 or rates.shape[1] != 2 or len(rates) < 3
            or not np.isfinite(rates).all() or np.any(rates < 0)):
        raise ValueError('Expected at least three finite, nonnegative two-rate vectors')
    norms = np.linalg.norm(rates, axis=1)
    if np.any(norms == 0):
        raise ValueError('Silent trials have no defined response shape')
    normalized = rates / norms[:, None]
    similarity = np.clip(normalized @ normalized.T, 0, 1)
    similarity = (similarity + similarity.T)/2
    np.fill_diagonal(similarity, 1)
    distance = 1-similarity
    hierarchy = linkage(squareform(distance), method='average', optimal_ordering=True)
    order = leaves_list(hierarchy)
    labels = np.ones(len(rates), dtype=int)
    candidates = []
    best_score = -np.inf
    for k in range(2, min(maximum_clusters, len(rates)-1)+1):
        proposed = cut_tree(hierarchy, n_clusters=k).ravel()
        smallest = int(np.bincount(proposed).min())
        score = float(silhouette_score(distance, proposed, metric='precomputed'))
        eligible = smallest >= minimum_cluster_size and distance.max() > 1e-12
        candidates.append(dict(clusters=k, silhouette=score, smallest_cluster=smallest, eligible=eligible))
        if eligible and score > best_score:
            best_score, labels = score, proposed+1
    # C1 has the lowest average bout contribution; labels remain local to each fit.
    clusters = sorted(np.unique(labels), key=lambda c: normalized[labels == c, 1].mean())
    mapping = {old: new+1 for new, old in enumerate(clusters)}
    labels = np.array([mapping[c] for c in labels])
    return dict(normalized=normalized, similarity=similarity, hierarchy=hierarchy,
                order=order, labels=labels, candidates=candidates,
                silhouette=best_score if np.isfinite(best_score) else np.nan)


def plot_neuron(unit, groups, output):
    fig = plt.figure(figsize=(13.5, 13.5))
    grid = fig.add_gridspec(6, 2, height_ratios=[.65, 3.3, .18, 1.5, 1.5, .36],
                           left=.08, right=.88, bottom=.11, top=.86, hspace=.62, wspace=.28)
    cmap = ListedColormap(['#bcbcbc'] + CLUSTER_COLORS)
    raw_axes = []
    for column, outcome in enumerate(OUTCOMES):
        group = groups[outcome]
        fit, trials = group['fit'], group['trials']
        order, labels = fit['order'], fit['labels']
        n, k = len(labels), int(labels.max())
        tree = fig.add_subplot(grid[0, column])
        drawn = dendrogram(fit['hierarchy'], ax=tree, no_labels=True,
                           color_threshold=0, above_threshold_color='#555555')
        np.testing.assert_array_equal(drawn['leaves'], order)
        cut_label = f'{k} clusters' if k > 1 else 'no qualifying split'
        tree.set_title(f'{outcome.upper()} · {n} trials · {cut_label}', fontsize=13, pad=10)
        tree.set_ylabel('Distance', fontsize=9)
        tree.spines[['top', 'right', 'bottom']].set_visible(False)
        tree.tick_params(axis='y', labelsize=8)
        matrix = fig.add_subplot(grid[1, column])
        image = matrix.imshow(fit['similarity'][np.ix_(order, order)], vmin=0, vmax=1,
                              cmap='viridis', interpolation='nearest', aspect='auto')
        boundaries = np.flatnonzero(np.diff(labels[order]))+.5
        for boundary in boundaries:
            matrix.axvline(boundary, color='white', lw=.8)
            matrix.axhline(boundary, color='white', lw=.8)
        matrix.set(xlabel='Trials in hierarchical order', ylabel='Trials in hierarchical order')
        ticks = np.unique([0, n//2, n-1])
        matrix.set_xticks(ticks, ticks+1)
        matrix.set_yticks(ticks, ticks+1)
        stripe = fig.add_subplot(grid[2, column])
        stripe.imshow(labels[order][None, :], cmap=cmap, vmin=-.5, vmax=4.5,
                      interpolation='nearest', aspect='auto')
        stripe.set_axis_off()
        shape = fig.add_subplot(grid[3, column])
        raw = fig.add_subplot(grid[4, column])
        raw_axes.append(raw)
        for c in range(1, k+1):
            member = labels == c
            color = CLUSTER_COLORS[c-1]
            normalized = fit['normalized'][member]
            mean = normalized.mean(axis=0)
            sd = normalized.std(axis=0)
            shape.plot([0, 1], mean, 'o-', color=color, lw=2,
                       label=f'C{c} (n={member.sum()})')
            shape.fill_between([0, 1], np.maximum(0, mean-sd), np.minimum(1, mean+sd),
                               color=color, alpha=.12)
            pooled = group['counts'][member].sum(axis=0) / group['durations'][member].sum(axis=0)
            raw.plot([0, 1], pooled, 'o-', color=color, lw=2)
        for axis in [shape, raw]:
            axis.set_xticks([0, 1], ['Cue → onset', 'Onset → offset'])
            axis.set_xlim(-.15, 1.15)
            axis.spines[['top', 'right']].set_visible(False)
            axis.grid(axis='y', alpha=.2)
        shape.set(ylim=(-.03, 1.06), ylabel='Normalized rate', title='Cluster shapes: mean ± SD')
        shape.legend(fontsize=8, ncol=2, loc='best', frameon=False)
        raw.set(ylabel='Firing rate (Hz)', title='Cluster rates: pooled spikes / duration')
        timeline = fig.add_subplot(grid[5, column])
        timeline.imshow(group['chronological_labels'][None, :], cmap=cmap, vmin=-.5, vmax=4.5,
                        aspect='auto', interpolation='nearest',
                        extent=[.5, len(trials)+.5, 0, 1])
        timeline.set(yticks=[], xlabel='Original trial order within outcome',
                     xticks=[1, len(trials)//2, len(trials)])
        timeline.tick_params(labelsize=9)
        score = f"{fit['silhouette']:.2f}" if np.isfinite(fit['silhouette']) else 'n/a'
        timeline.set_title(f'Silhouette {score} · {group["silent"]} silent · '
                           f'{group["invalid"]} invalid intervals', fontsize=9)
    upper = max(axis.get_ylim()[1] for axis in raw_axes)
    for axis in raw_axes:
        axis.set_ylim(0, upper)
    cax = fig.add_axes([.91, .50, .018, .23])
    fig.colorbar(image, cax=cax, label='Cosine similarity of two-interval shape')
    fig.suptitle(f'Neuron {unit.unit_id} · {unit.region} · {unit.cell_type} · original row {unit.row_rank}',
                 fontsize=20, y=.97)
    fig.text(.48, .931, 'Individual trials · Two features: pre-bout and during-bout firing rates',
             ha='center', fontsize=12)
    fig.text(.48, .905, 'Shape normalized per trial · Average-linkage hierarchy · '
             'Separate reward and omission fits', ha='center', fontsize=11)
    fig.legend(handles=[Patch(facecolor='#bcbcbc', label='Silent / invalid: not clustered')],
               loc='lower center', bbox_to_anchor=(.48, .047), frameon=False, fontsize=10)
    fig.text(.48, .018, 'Exploratory cuts; clusters can divide a continuum. C1 → C4: increasing bout contribution within each fit.\n'
             'Cluster-shape differences use the same data as clustering; they are descriptive, not independent validation.',
             ha='center', fontsize=9)
    path = output/f'neuron_{unit.unit_id}_trial_clusters.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f'Saved {path}', flush=True)


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    selected_count = int(cfg.bottom_neurons)
    maximum_clusters = int(cfg.maximum_clusters)
    if (selected_count < 1 or not 2 <= maximum_clusters <= len(CLUSTER_COLORS)
            or int(cfg.minimum_cluster_trials) < 2 or not 0 < cfg.minimum_cluster_fraction <= .5):
        raise ValueError('Invalid neuron count or cluster-cut settings')
    rows = pd.read_csv(source/'row_order.csv').sort_values('row_rank')
    if len(rows) < selected_count or not rows.unit_id.is_unique:
        raise ValueError('Insufficient or duplicate source neurons')
    selected_units = rows.tail(selected_count)
    trials = pd.read_csv(source/'trials.csv')
    with np.load(source/'cache/bout_preference.npz') as cache:
        np.testing.assert_array_equal(cache['trial_indices'], trials.trial_index)
        unit_indices = pd.Index(cache['unit_ids']).get_indexer(selected_units.unit_id)
        if np.any(unit_indices < 0):
            raise ValueError('Selected neurons are missing from the spike-count cache')
        counts = np.stack([cache['cue_to_onset_counts'][:, unit_indices],
                           cache['within_bout_counts'][:, unit_indices]], axis=-1)
        durations = cache['interval_durations_s'].copy()
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    selected_units.to_csv(output/'selected_neurons.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    summaries, memberships, profiles, scores = [], [], [], []
    for u, unit in enumerate(selected_units.itertuples(index=False)):
        groups = {}
        for outcome in OUTCOMES:
            indices = np.flatnonzero(trials.outcome.eq(outcome))
            subset = trials.iloc[indices].copy().reset_index(drop=True)
            trial_counts, exposure = counts[indices, u], durations[indices]
            valid = (subset.status.eq('included').to_numpy() & np.isfinite(exposure).all(axis=1)
                     & (exposure > 0).all(axis=1) & np.isfinite(trial_counts).all(axis=1))
            rates = np.full_like(trial_counts, np.nan)
            rates[valid] = trial_counts[valid]/exposure[valid]
            silent = valid & (trial_counts.sum(axis=1) == 0)
            usable = valid & ~silent
            if usable.sum() < 3:
                raise ValueError(f'Neuron {unit.unit_id}, {outcome}: insufficient active trials')
            minimum_size = max(int(cfg.minimum_cluster_trials),
                               int(np.ceil(cfg.minimum_cluster_fraction*usable.sum())))
            fit = cluster_trial_shapes(rates[usable], maximum_clusters, minimum_size)
            chronological_labels = np.zeros(len(subset), dtype=int)
            chronological_labels[usable] = fit['labels']
            leaf_rank = np.full(len(subset), np.nan)
            leaf_rank[np.flatnonzero(usable)[fit['order']]] = np.arange(1, usable.sum()+1)
            identity = dict(unit_id=int(unit.unit_id), outcome=outcome)
            table = subset[['trial_index', 'outcome_trial', 'cue_s', 'onset_s', 'offset_s']].copy()
            table['unit_id'] = unit.unit_id
            table['outcome'] = outcome
            table['status'] = np.where(~valid, 'invalid_interval', np.where(silent, 'silent', 'clustered'))
            table['cluster'] = chronological_labels
            table['leaf_rank'] = leaf_rank
            table['pre_bout_rate_hz'], table['during_bout_rate_hz'] = rates.T
            memberships.append(table)
            summaries.append(dict(**identity, trials=len(subset), clustered_trials=int(usable.sum()),
                                  silent_trials=int(silent.sum()), invalid_trials=int((~valid).sum()),
                                  clusters=int(fit['labels'].max()), silhouette=fit['silhouette'],
                                  minimum_cluster_size=minimum_size))
            scores.extend(dict(**identity, **candidate) for candidate in fit['candidates'])
            for c in np.unique(fit['labels']):
                member = fit['labels'] == c
                pooled = trial_counts[usable][member].sum(axis=0)/exposure[usable][member].sum(axis=0)
                normalized = fit['normalized'][member]
                profiles.append(dict(**identity, cluster=int(c), trials=int(member.sum()),
                    pre_bout_rate_hz=pooled[0], during_bout_rate_hz=pooled[1],
                    mean_pre_shape=normalized[:, 0].mean(), mean_bout_shape=normalized[:, 1].mean(),
                    sd_pre_shape=normalized[:, 0].std(), sd_bout_shape=normalized[:, 1].std(),
                    median_pre_spikes=np.median(trial_counts[usable][member, 0]),
                    median_bout_spikes=np.median(trial_counts[usable][member, 1]),
                    median_pre_duration_s=np.median(exposure[usable][member, 0]),
                    median_bout_duration_s=np.median(exposure[usable][member, 1])))
            np.savez_compressed(output/f'cache/neuron_{unit.unit_id}_{outcome}.npz',
                similarity=fit['similarity'], hierarchy=fit['hierarchy'], leaf_order=fit['order'],
                trial_indices=subset.trial_index.to_numpy()[usable], cluster=fit['labels'],
                normalized_rates=fit['normalized'])
            groups[outcome] = dict(fit=fit, trials=subset, counts=trial_counts[usable],
                                   durations=exposure[usable], chronological_labels=chronological_labels,
                                   silent=int(silent.sum()), invalid=int((~valid).sum()))
        plot_neuron(unit, groups, output)
    pd.DataFrame(summaries).to_csv(output/'clustering_summary.csv', index=False)
    pd.concat(memberships, ignore_index=True).to_csv(output/'trial_clusters.csv', index=False)
    pd.DataFrame(profiles).to_csv(output/'cluster_profiles.csv', index=False)
    pd.DataFrame(scores).to_csv(output/'hierarchy_cut_scores.csv', index=False)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    from src.experiments.tuning.cue_bout_cluster_responses import run as plot_responses
    plot_responses(cfg)
