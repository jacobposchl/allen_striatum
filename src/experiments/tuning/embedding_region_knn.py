"""Frozen-embedding kNN readout, keeping each neuron's trials in one fold."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn import config_context
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def neuron_scores(probability, labels, unit_index):
    """Return per-neuron trial accuracy and mean ACB probability."""
    units, inverse = np.unique(unit_index, return_inverse=True)
    count = np.bincount(inverse)
    truth = np.array([labels[inverse == i][0] for i in range(len(units))])
    correct = np.bincount(inverse, weights=(probability >= .5) == labels) / count
    mean_probability = np.bincount(inverse, weights=probability) / count
    return units, truth, correct, mean_probability, count


def balanced_interval(values, labels, draws, rng):
    """Stratified neuron bootstrap; trials are not independent replicates."""
    groups = [values[labels == region] for region in (0, 1)]
    estimate = np.mean([group.mean() for group in groups])
    bootstrap = sum(group[rng.integers(len(group), size=(draws, len(group)))].mean(1)
                    for group in groups) / 2
    low, high = np.quantile(bootstrap, [.025, .975])
    return estimate, low, high


def plot_results(summary, output, primary):
    selected = summary.loc[summary.k.eq(primary)]
    fig = plt.figure(figsize=(14, 8.5))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.3, 1], hspace=.6, wspace=.5)
    ax = fig.add_subplot(grid[0, :])
    x = np.arange(len(CONDITIONS))
    for space, offset, color in [('embedding_128d', -.17, '#256c9b'),
                                  ('spike_counts', .17, '#c89030')]:
        part = selected.loc[selected.space.eq(space)].set_index('condition').loc[list(CONDITIONS)]
        center = part.balanced_accuracy.to_numpy() * 100
        errors = np.stack([center - part.ci_low.to_numpy() * 100,
                           part.ci_high.to_numpy() * 100 - center])
        ax.bar(x + offset, center, .32, yerr=errors, color=color, capsize=4,
               label='128D embeddings' if space == 'embedding_128d' else 'Pre/post spike counts')
        for xpos, value in zip(x + offset, center):
            ax.text(xpos, 2, f'{value:.1f}%', ha='center', color='white', fontsize=11, weight='bold')
    ax.axhline(50, color='#555555', linestyle='--', lw=1, label='Chance / constant-class predictor')
    ax.set(ylim=(0, 100), ylabel='Neuron-balanced trial accuracy (%)',
           xticks=x, xticklabels=[c.replace('_', ' ').title() for c in CONDITIONS])
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.19), ncol=3, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    for j, condition in enumerate(CONDITIONS):
        row = selected.loc[selected.space.eq('embedding_128d') & selected.condition.eq(condition)].iloc[0]
        matrix = np.array([[row.cp_recall, 1 - row.cp_recall], [1 - row.acb_recall, row.acb_recall]])
        axis = fig.add_subplot(grid[1, j])
        axis.imshow(matrix, cmap='Blues', vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                axis.text(b, a, f'{matrix[a,b]:.1%}', ha='center', va='center', fontsize=13,
                          color='white' if matrix[a,b] > .6 else 'black')
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['CP', 'ACB'], yticklabels=['CP', 'ACB'],
                 xlabel='Predicted region', ylabel='Recorded region' if j == 0 else '',
                 title=condition.replace('_', ' ').title())
    fig.suptitle(f'CP versus ACB decoding · k = {primary} · held-out neurons', fontsize=18, y=.995)
    fig.subplots_adjust(left=.08, right=.98, top=.85, bottom=.13)
    fig.text(.08, .025, 'December 10 session; four separate decoders. Entire neurons held out in 5-fold cross-validation.\n'
             'Each neuron has equal scoring weight within its region. Error bars: 95% neuron-bootstrap intervals.\n'
             'Frozen encoder previously trained on this session; this tests the region readout, not generalization to a new session.', fontsize=10)
    fig.savefig(output / 'region_knn_decoding.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    frame = pd.read_csv(cfg.points)
    units, trials = pd.read_csv(source / 'units.csv'), pd.read_csv(source / 'trials.csv')
    if frame.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Each neuron/trial must appear only once')
    if not frame.region.isin(['CP', 'ACB']).all() or (frame.cue_window_spike_count <= 0).any():
        raise ValueError('Expected CP/ACB points with nonzero cue-window activity')
    ks = sorted(set(map(int, cfg.neighbors)))
    if cfg.primary_neighbors not in ks or min(ks) < 1 or any(k % 2 == 0 for k in ks):
        raise ValueError('Specify positive odd k values including primary_neighbors')
    if cfg.permutations < 1 or cfg.bootstrap_samples < 1 or cfg.folds < 2:
        raise ValueError('Invalid resampling configuration')
    ui = pd.Series(np.arange(len(units)), index=units.id).loc[frame.unit_id].to_numpy()
    ti = pd.Series(np.arange(len(trials)), index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    np.testing.assert_array_equal(units.ccf_acronym.to_numpy()[ui], frame.region)
    with np.load(source / 'cache/trained_full.npz') as cache:
        np.testing.assert_array_equal(cache['unit_indices'], np.arange(len(units)))
        vectors = cache['embedding'][ti, :, ui].astype(np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(vectors).all():
        raise ValueError('Invalid embeddings')
    vectors /= norms
    vectors = vectors.mean(axis=1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError('Invalid averaged embedding')
    vectors /= norms
    with np.load(source / 'cache/behavior_controls.npz') as cache:
        counts = cache['rates'][ti, :, ui]
    np.testing.assert_allclose(counts, frame[['pre_spikes', 'post_spikes']].to_numpy())
    np.testing.assert_allclose(counts.sum(axis=1), frame.cue_window_spike_count)
    active_units = np.unique(ui)
    labels_by_unit = units.ccf_acronym.eq('ACB').to_numpy().astype(int)
    if min(np.bincount(labels_by_unit[active_units])) < cfg.folds:
        raise ValueError('Too few neurons per region for the requested folds')
    folds_by_unit = np.full(len(units), -1, dtype=int)
    splitter = StratifiedKFold(n_splits=cfg.folds, shuffle=True, random_state=cfg.seed)
    for fold, (_, test) in enumerate(splitter.split(active_units, labels_by_unit[active_units])):
        folds_by_unit[active_units[test]] = fold
    frame['fold'] = folds_by_unit[ui]
    assert (frame.groupby('unit_id').fold.nunique() == 1).all()
    # Label shuffles preserve each fold's region totals and move all trials of
    # a neuron together. Neighbor searches depend only on features and folds.
    rng = np.random.default_rng(cfg.seed)
    shuffled = np.tile(labels_by_unit, (cfg.permutations, 1))
    for permutation in range(cfg.permutations):
        for fold in range(cfg.folds):
            members = active_units[folds_by_unit[active_units] == fold]
            shuffled[permutation, members] = rng.permutation(labels_by_unit[members])
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(f'{len(frame):,} points; {len(active_units)} neurons; '
          f'CP={(labels_by_unit[active_units] == 0).sum()}, ACB={(labels_by_unit[active_units] == 1).sum()}', flush=True)
    summaries, neuron_rows, point_rows = [], [], []
    for condition in CONDITIONS:
        rows = np.flatnonzero(frame.condition.eq(condition))
        part = frame.iloc[rows].copy().reset_index(drop=True)
        point_units = ui[rows]
        point_labels = labels_by_unit[point_units]
        unit_ids, inverse = np.unique(point_units, return_inverse=True)
        unit_counts = np.bincount(inverse)
        region_labels = labels_by_unit[unit_ids]
        out = part[['condition', 'unit_id', 'stored_trial_index', 'region', 'fold']].copy()
        space_scores = {}
        for space, values, metric in [('embedding_128d', vectors[rows], 'cosine'),
                                       ('spike_counts', np.log1p(counts[rows]), 'euclidean')]:
            neighbors = np.full((len(part), max(ks)), -1, dtype=int)
            for fold in range(cfg.folds):
                train, test = np.flatnonzero(part.fold.ne(fold)), np.flatnonzero(part.fold.eq(fold))
                assert not np.intersect1d(point_units[train], point_units[test]).size
                if len(train) < max(ks) or not len(test):
                    raise ValueError(f'Insufficient points for {condition}, fold {fold}')
                training, testing = values[train], values[test]
                if space == 'spike_counts':
                    scaler = StandardScaler().fit(training)
                    training, testing = scaler.transform(training), scaler.transform(testing)
                with config_context(working_memory=256):
                    model = NearestNeighbors(n_neighbors=max(ks), metric=metric, algorithm='brute', n_jobs=1).fit(training)
                    indices = model.kneighbors(testing, return_distance=False)
                neighbors[test] = point_units[train[indices]]
            assert (neighbors >= 0).all() and not (neighbors == point_units[:, None]).any()
            votes = np.cumsum(labels_by_unit[neighbors], axis=1)
            for k in ks:
                probability = votes[:, k - 1] / k
                ids, truth, correct, mean_probability, n = neuron_scores(probability, point_labels, point_units)
                estimate, low, high = balanced_interval(correct, truth, cfg.bootstrap_samples, rng)
                row = dict(condition=condition, space=space, k=k, points=len(part), neurons=len(ids),
                           cp_neurons=int((truth == 0).sum()), acb_neurons=int((truth == 1).sum()),
                           balanced_accuracy=estimate, ci_low=low, ci_high=high,
                           cp_recall=correct[truth == 0].mean(), acb_recall=correct[truth == 1].mean(),
                           neuron_aggregated_balanced_accuracy=np.mean([((mean_probability[truth == region] >= .5) == region).mean() for region in (0, 1)]))
                summaries.append(row)
                for unit, y, score, prob, size in zip(ids, truth, correct, mean_probability, n):
                    neuron_rows.append(dict(condition=condition, space=space, k=k, unit_id=units.id.iloc[unit],
                                            region='ACB' if y else 'CP', fold=folds_by_unit[unit], points=size,
                                            trial_accuracy=score, mean_acb_probability=prob))
                if k == cfg.primary_neighbors:
                    out[f'{space}_acb_probability'] = probability
                    space_scores[space] = correct
                    null = np.empty(cfg.permutations)
                    for permutation, permuted_labels in enumerate(shuffled):
                        predicted = permuted_labels[neighbors[:, :k]].mean(axis=1) >= .5
                        accuracy = np.bincount(inverse, weights=predicted == permuted_labels[point_units]) / unit_counts
                        shuffled_truth = permuted_labels[unit_ids]
                        null[permutation] = np.mean([accuracy[shuffled_truth == region].mean() for region in (0, 1)])
                    row.update(shuffle_mean=null.mean(), shuffle_low=np.quantile(null, .025),
                               shuffle_high=np.quantile(null, .975),
                               permutation_p=(1 + (null >= estimate).sum()) / (len(null) + 1))
            print(f'{condition}: {space} done', flush=True)
        delta, low, high = balanced_interval(space_scores['embedding_128d'] - space_scores['spike_counts'],
                                            region_labels, cfg.bootstrap_samples, rng)
        for row in summaries:
            if row['condition'] == condition and row['space'] == 'embedding_128d' and row['k'] == cfg.primary_neighbors:
                row.update(accuracy_minus_spike_counts=delta, difference_ci_low=low, difference_ci_high=high)
        point_rows.append(out)
    summary = pd.DataFrame(summaries)
    for space in summary.space.unique():
        selected = summary.index[summary.space.eq(space) & summary.k.eq(cfg.primary_neighbors)]
        order = selected[np.argsort(summary.loc[selected, 'permutation_p'].to_numpy())]
        adjusted = np.maximum.accumulate(summary.loc[order, 'permutation_p'].to_numpy() * np.arange(len(order), 0, -1))
        summary.loc[order, 'permutation_p_holm'] = np.minimum(1, adjusted)
    summary.to_csv(output / 'summary.csv', index=False)
    pd.DataFrame(neuron_rows).to_csv(output / 'neuron_predictions.csv', index=False)
    pd.concat(point_rows, ignore_index=True).to_csv(output / 'point_predictions.csv', index=False)
    plot_results(summary, output, cfg.primary_neighbors)
    print(summary.loc[summary.k.eq(cfg.primary_neighbors), ['condition', 'space', 'balanced_accuracy',
          'ci_low', 'ci_high', 'cp_recall', 'acb_recall', 'permutation_p_holm']].to_string(index=False), flush=True)
    print(f'Saved {output}', flush=True)
