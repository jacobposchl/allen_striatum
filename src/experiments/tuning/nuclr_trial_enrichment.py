"""Exact cross-neuron, cross-trial KNN agreement with trial-level nulls."""
from collections import Counter
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.spatial.distance import cdist
import torch

from src.common.checkpoints import checkpoint_run_dir, checkpoint_signature, load_checkpoint
from src.data.dataset import BrainsetsDataset
from src.data.loading import PairDataset
from src.data.recording import discover_recordings
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


TARGETS = {'choice': np.arange(4) // 2, 'outcome': np.arange(4) % 2,
           'choice_outcome': np.arange(4)}


def audit_training(identity, output):
    path = Path(identity.encoder_checkpoint)
    if checkpoint_signature(path) != identity.encoder_signature:
        raise ValueError('Checkpoint hash differs from the plotted encoder')
    saved = load_checkpoint(path)
    cfg = OmegaConf.create(saved['config'])
    directory = checkpoint_run_dir(path)
    manifest = pd.read_csv(directory / 'data_manifest.csv')
    discovered = discover_recordings(Path(cfg.data.root))
    dataset = BrainsetsDataset(cfg.data, cfg.cohort)
    keys = set(map(tuple, saved['recording_keys']))
    if keys != set(dataset.keys()) or dataset.fingerprint != saved['data_fingerprint']:
        raise ValueError('Live training selection differs from checkpoint')
    if set(manifest.id) != {row['id'] for row in discovered}:
        raise ValueError('Saved manifest does not cover all currently discovered recordings')
    manifest['in_checkpoint'] = [
        (str(row.animal), f'{row.session}/{row.recording}') in keys for row in manifest.itertuples()]
    np.testing.assert_array_equal(manifest.in_checkpoint, manifest.status.eq('ready'))
    pairs = PairDataset(dataset, cfg.sampling, True, max_open_sessions=int(cfg.max_open_sessions))
    try:
        indices = pairs.indices(dataset.keys(), int(cfg.seed) + 1001)
        counts = Counter(index.key for index in indices)
    finally:
        pairs.close()
    if set(counts) != keys or min(counts.values()) <= 0:
        raise ValueError('Some checkpoint recordings supply no training windows')
    history = pd.DataFrame(saved['history'])
    assert saved['epoch'] == 10 and history.epoch.tolist() == list(range(1, 11))
    assert cfg.max_steps_per_epoch is None and history.train_pairs.eq(len(indices)).all()
    assert history.train_steps.eq(int(np.ceil(len(indices) / cfg.batch_size))).all()
    assert cfg.cohort is None and cfg.data.regions is None
    assert not any('forecast' in name for name in saved['model'])
    manifest['paired_windows_per_epoch'] = [
        counts.get((str(row.animal), f'{row.session}/{row.recording}'), 0) for row in manifest.itertuples()]
    manifest.to_csv(output / 'training_cohort_audit.csv', index=False)
    print(f'Training audit: {len(keys)}/{len(manifest)} processed recordings included; '
          f'{(~manifest.in_checkpoint).sum()} excluded. Exact checkpoint hash and data fingerprint verified.', flush=True)
    print(manifest.loc[~manifest.in_checkpoint].reason.value_counts().to_string(), flush=True)


@torch.inference_mode()
def exact_neighbors(values, units, trials, k, metric, device, batch_size):
    """Exclude every same-neuron or same-trial candidate before taking top k."""
    x = torch.as_tensor(values, dtype=torch.float64, device=device)
    if metric == 'cosine':
        x = torch.nn.functional.normalize(x, dim=-1)
    unit_tensor = torch.as_tensor(units, device=device)
    trial_tensor = torch.as_tensor(trials, device=device)
    squared = (x * x).sum(-1)
    result = np.empty((len(x), k), dtype=np.int32)
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        distance = x[start:stop] @ x.T
        if metric == 'cosine':
            distance = 1 - distance
        else:
            distance = squared[start:stop, None] + squared[None] - 2 * distance
        forbidden = ((unit_tensor[start:stop, None] == unit_tensor[None])
                     | (trial_tensor[start:stop, None] == trial_tensor[None]))
        distance.masked_fill_(forbidden, float('inf'))
        closest = torch.topk(distance, k, dim=1, largest=False, sorted=True)
        if not torch.isfinite(closest.values).all():
            raise ValueError('Too few eligible neighbors')
        result[start:stop] = closest.indices.cpu().numpy()
    assert not (units[result] == units[:, None]).any()
    assert not (trials[result] == trials[:, None]).any()
    # Independent CPU distances verify representative searches, including tie-safe distance comparisons.
    for query in np.linspace(0, len(x) - 1, 12, dtype=int):
        distances = cdist(values[query:query + 1], values, metric=metric)[0]
        distances[(units == units[query]) | (trials == trials[query])] = np.inf
        np.testing.assert_allclose(distances[result[query]], np.sort(distances)[:k], atol=1e-9, rtol=1e-7)
    return result


def random_agreement(labels, units, trials):
    """Exact per-query same-label probability in its eligible candidate pool."""
    classes = int(labels.max()) + 1
    unit_counts, trial_counts = np.bincount(units), np.bincount(trials)
    totals = np.bincount(labels, minlength=classes)
    unit_labels = np.bincount(units * classes + labels,
                              minlength=len(unit_counts) * classes).reshape(-1, classes)
    denominator = len(labels) - unit_counts[units] - trial_counts[trials] + 1
    numerator = totals[labels] - unit_labels[units, labels] - trial_counts[trials] + 1
    probability = numerator / denominator
    for query in np.linspace(0, len(labels) - 1, 12, dtype=int):
        allowed = (units != units[query]) & (trials != trials[query])
        np.testing.assert_allclose(probability[query], (labels[allowed] == labels[query]).mean())
    return probability


def graph_agreement(graph, conditions):
    """Evaluate all three labels on a trial-to-trial neighbor-count graph."""
    cell = conditions[:, None] * 4 + conditions[None]
    confusion = np.bincount(cell.ravel(), weights=graph.ravel(), minlength=16).reshape(4, 4)
    return np.array([confusion[labels[:, None] == labels[None]].sum() / confusion.sum()
                     for labels in TARGETS.values()])


def plot_results(summary, cfg, output):
    selected = summary.loc[summary.k.eq(cfg.primary_neighbors)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    x = np.arange(3)
    for ax, field, title in zip(axes, ['enrichment', 'time_shuffle_enrichment'],
                               ['Relative to eligible random neighbors', 'Relative to shuffling within 5-minute periods']):
        for space, offset, color, label in [('embedding_128d', -.18, '#0072b2', '128D embeddings'),
                                             ('umap_2d', .18, '#d55e00', 'Displayed UMAP')]:
            part = selected.loc[selected.space.eq(space)].set_index('target').loc[list(TARGETS)]
            bars = ax.bar(x + offset, part[field], .34, color=color, label=label)
            ax.bar_label(bars, labels=[f'{v:.3f}×' for v in part[field]], padding=4, fontsize=10)
        ax.axhline(1, color='#555555', ls='--', lw=1)
        ax.set(xticks=x, xticklabels=['Choice', 'Outcome', 'Four-way'], title=title)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Same-label KNN enrichment (1 = reference)')
    axes[0].legend(frameon=False)
    upper = max(selected.enrichment.max(), selected.time_shuffle_enrichment.max())
    axes[0].set_ylim(0, upper * 1.22)
    fig.suptitle(f'December 10 · Individual neuron–trial embeddings · k = {cfg.primary_neighbors}', fontsize=16)
    fig.tight_layout(rect=(0, .18, 1, .94))
    fig.text(.06, .04, 'Same-neuron and same-trial neighbors excluded; every plotted point is a query. No trial averaging.\n'
             f'128D cosine distance; UMAP Euclidean distance. {cfg.permutations} trial-level permutations per null; choice/outcome pairs move together.\n'
             'Descriptive organization in a training recording; enrichment is not held-out decoding accuracy.', fontsize=10)
    fig.savefig(output / 'knn_label_enrichment.png', dpi=200, facecolor='white')
    plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    saved = OmegaConf.load(source / 'config.yaml')
    audit_training(saved.checkpoint_identity, output)
    points_path = source / 'trial_condition_umap_coordinates.csv'
    frame = pd.read_csv(points_path)
    if frame.duplicated(['unit_id', 'stored_trial_index']).any() or not frame.cue_window_spike_count.gt(0).all():
        raise ValueError('Expected unique nonzero-spike neuron–trial points')
    _, units = np.unique(frame.unit_id, return_inverse=True)
    trial_ids, trials = np.unique(frame.stored_trial_index, return_inverse=True)
    trial_table = frame.groupby('stored_trial_index').agg(condition=('condition', 'first'),
                    cue_time_s=('cue_time_s', 'first'), unique_conditions=('condition', 'nunique')).loc[trial_ids]
    assert trial_table.unique_conditions.eq(1).all()
    codes = {condition: i for i, condition in enumerate(CONDITIONS)}
    trial_conditions = trial_table.condition.map(codes).to_numpy(dtype=int)
    cache_path = source.parent / 'cache/cue_embeddings.npz'
    with np.load(cache_path) as cached:
        ui = pd.Series(np.arange(len(cached['unit_id'])), index=cached['unit_id']).loc[frame.unit_id].to_numpy()
        ti = pd.Series(np.arange(len(cached['stored_trial_index'])), index=cached['stored_trial_index']).loc[frame.stored_trial_index].to_numpy()
        vectors = cached['embedding'][ti, ui].astype(np.float64)
        np.testing.assert_array_equal(cached['phase_counts'][ti, ui], frame[['pre_spikes', 'post_spikes']])
    assert np.isfinite(vectors).all() and (np.linalg.norm(vectors, axis=1) > 0).all()
    ks = sorted(set(map(int, cfg.neighbors)))
    if min(ks) < 1 or cfg.primary_neighbors not in ks or cfg.permutations < 1:
        raise ValueError('Invalid KNN or permutation settings')
    rng = np.random.default_rng(cfg.seed)
    time_blocks = np.floor(trial_table.cue_time_s.to_numpy() / cfg.time_block_s).astype(int)
    groups = [np.flatnonzero(time_blocks == block) for block in np.unique(time_blocks)]
    shuffled = {}
    for null in ['global', 'time']:
        permutations = np.empty((cfg.permutations, len(trial_ids)), dtype=int)
        for draw in range(cfg.permutations):
            labels = trial_conditions.copy()
            for group in ([np.arange(len(labels))] if null == 'global' else groups):
                labels[group] = rng.permutation(labels[group])
            permutations[draw] = labels
        shuffled[null] = permutations
    cache_dir = output / 'cache'
    cache_dir.mkdir(exist_ok=True)
    signature = hashlib.sha256(points_path.read_bytes() + cache_path.read_bytes()).hexdigest()
    rows, class_rows, null_rows = [], [], []
    for space, values, metric in [('embedding_128d', vectors, 'cosine'),
                                  ('umap_2d', frame[['umap_1', 'umap_2']].to_numpy(), 'euclidean')]:
        neighbor_path = cache_dir / f'{space}_neighbors.npz'
        neighbors = None
        if neighbor_path.exists():
            with np.load(neighbor_path) as cached:
                if str(cached['signature']) == signature and cached['neighbors'].shape == (len(frame), max(ks)):
                    neighbors = cached['neighbors']
        if neighbors is None:
            print(f'{space}: exact neighbor search for {len(frame):,} points, excluding same neuron/trial.', flush=True)
            neighbors = exact_neighbors(values, units, trials, max(ks), metric,
                                        cfg.device, int(cfg.distance_batch_size))
            np.savez_compressed(neighbor_path, neighbors=neighbors, signature=signature)
        assert not (units[neighbors] == units[:, None]).any() and not (trials[neighbors] == trials[:, None]).any()
        for k in ks:
            graph = np.bincount((trials[:, None] * len(trial_ids) + trials[neighbors[:, :k]]).ravel(),
                               minlength=len(trial_ids) ** 2).reshape(len(trial_ids), len(trial_ids))
            assert np.trace(graph) == 0 and graph.sum() == len(frame) * k
            observed = graph_agreement(graph, trial_conditions)
            primary_rows = []
            for target_index, (target, mapping) in enumerate(TARGETS.items()):
                labels = mapping[trial_conditions][trials]
                reference = random_agreement(labels, units, trials)
                per_point = (labels[neighbors[:, :k]] == labels[:, None]).mean(1)
                np.testing.assert_allclose(observed[target_index], per_point.mean())
                row = dict(space=space, target=target, k=k, points=len(frame), neurons=len(np.unique(units)),
                           trials=len(trial_ids), observed_agreement=observed[target_index],
                           random_agreement=reference.mean(), enrichment=observed[target_index] / reference.mean())
                rows.append(row)
                primary_rows.append(row)
                if k == cfg.primary_neighbors:
                    names = {'choice': ['Left', 'Right'], 'outcome': ['Reward', 'Omission'],
                             'choice_outcome': list(CONDITIONS)}[target]
                    for label, name in enumerate(names):
                        selected = labels == label
                        class_rows.append(dict(space=space, target=target, label=name, k=k,
                            points=int(selected.sum()), observed_agreement=per_point[selected].mean(),
                            random_agreement=reference[selected].mean(),
                            enrichment=per_point[selected].mean() / reference[selected].mean()))
            if k == cfg.primary_neighbors:
                for null, permutations in shuffled.items():
                    null_scores = np.stack([graph_agreement(graph, labels) for labels in permutations])
                    for index, target in enumerate(TARGETS):
                        values_null = null_scores[:, index]
                        primary_rows[index].update({f'{null}_shuffle_mean': values_null.mean(),
                            f'{null}_shuffle_low': np.quantile(values_null, .025),
                            f'{null}_shuffle_high': np.quantile(values_null, .975),
                            f'{null}_shuffle_enrichment': observed[index] / values_null.mean(),
                            f'{null}_permutation_p': (1 + (values_null >= observed[index]).sum()) / (len(values_null) + 1)})
                        null_rows.extend(dict(space=space, target=target, null=null, permutation=i,
                                              agreement=score) for i, score in enumerate(values_null))
        print(f'{space}: completed all k values and trial-level shuffles.', flush=True)
    summary = pd.DataFrame(rows)
    primary = summary.k.eq(cfg.primary_neighbors)
    for null in shuffled:
        indices = summary.index[primary]
        order = indices[np.argsort(summary.loc[indices, f'{null}_permutation_p'])]
        adjusted = np.maximum.accumulate(summary.loc[order, f'{null}_permutation_p'].to_numpy() * np.arange(len(order), 0, -1))
        summary.loc[order, f'{null}_p_holm'] = np.minimum(1, adjusted)
    summary.to_csv(output / 'knn_enrichment.csv', index=False)
    pd.DataFrame(class_rows).to_csv(output / 'class_enrichment.csv', index=False)
    pd.DataFrame(null_rows).to_csv(output / 'trial_shuffle_reference.csv', index=False)
    cfg.checkpoint_identity = saved.checkpoint_identity
    cfg.input_signature = signature
    cfg.neighbor_exclusions = ['same neuron', 'same trial']
    cfg.weighting = 'Equal weight per plotted neuron-trial query'
    cfg.enrichment_definition = 'Mean same-label neighbor fraction divided by mean eligible-pool same-label probability'
    OmegaConf.save(cfg, output / 'config.yaml')
    plot_results(summary, cfg, output)
    print(summary.loc[primary, ['space', 'target', 'observed_agreement', 'random_agreement', 'enrichment',
                               'time_shuffle_enrichment', 'global_p_holm', 'time_p_holm']].to_string(index=False), flush=True)
