"""Sensitivity of both clustering stages to recording-time block resampling.

Neural network weights, masks, baseline estimates, and neuron scales stay fixed.
Held-out trials never fit centroids, response templates, or label correspondences.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


def resample_blocks(block_ids, rng):
    blocks = np.unique(block_ids)
    drawn = rng.choice(blocks, len(blocks), replace=True)
    indices = np.concatenate([np.flatnonzero(block_ids == block) for block in drawn])
    return indices, drawn


def context_overlap(reference, candidate, count):
    table = np.zeros((count, count), dtype=int)
    np.add.at(table, (reference, candidate), 1)
    union = table.sum(0)[None] + table.sum(1)[:, None] - table
    jaccard = np.divide(table, union, out=np.zeros_like(table, dtype=float), where=union > 0)
    rows, columns = linear_sum_assignment(-jaccard)
    mapping = np.empty(count, dtype=int)
    mapping[columns] = rows
    return mapping, table, jaccard[rows, columns]


def match_templates(reference, candidate):
    distances = cdist(reference, candidate)
    rows, columns = linear_sum_assignment(distances ** 2)
    mapping = np.empty(len(candidate), dtype=int)
    mapping[columns] = rows
    return mapping, candidate[columns], distances[rows, columns]


def identify_families(reference, candidate):
    """Allow multiple refit centroids per reference family and explicitly absent families."""
    distances = cdist(candidate, reference)
    mapping = distances.argmin(1)
    representatives = np.full_like(reference, np.nan)
    displacement = np.full(len(reference), np.inf)
    for k in range(len(reference)):
        members = np.flatnonzero(mapping == k)
        if len(members):
            closest = members[np.argmin(distances[members, k])]
            representatives[k] = candidate[closest]
            displacement[k] = distances[closest, k]
    return mapping, representatives, displacement


def propagate_memberships(table, candidate_memberships, response_count):
    """Follow every anchor trial through the new context and response assignments.

    This preserves trial-context splits/mergers instead of forcing one candidate
    context to stand in for each entire reference context.
    """
    fractions = table / table.sum(1, keepdims=True)
    one_hot = np.eye(response_count)[candidate_memberships]
    return np.einsum('gc,ncr->ngr', fractions, one_hot)


def run(cfg):
    source, reference, output = Path(cfg.source), Path(cfg.reference), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    if cfg.repeats < 2:
        raise ValueError('At least two resamples are required')
    checkpoint = torch.load(source / 'checkpoint_best.pt', map_location='cpu', weights_only=False)
    if checkpoint['epoch'] != checkpoint['config']['epochs']:
        raise ValueError('Saved prediction cache must correspond to the best checkpoint')
    key, epoch = checkpoint['recording'], checkpoint['epoch']
    trials = pd.read_csv(reference / 'trial_contexts.csv')
    units = pd.read_csv(source / 'recordings' / key / 'units.csv')
    if checkpoint['unit_ids'] != units.id.astype(int).tolist() or checkpoint['trial_split'] != trials.split.tolist():
        raise ValueError('Checkpoint and reference identities/splits disagree')
    train = trials.split.eq('train').to_numpy()
    held = trials.split.eq('validation').to_numpy()
    if not (train | held).all():
        raise ValueError('This analysis expects the existing train/validation trial set')
    original_contexts = trials.context.to_numpy() - 1
    membership = pd.read_csv(reference / 'neuron_memberships.csv').set_index('unit_id').loc[units.id]
    group_count = len(np.unique(original_contexts))
    original_labels = membership[[f'context_{k + 1}' for k in range(group_count)]].to_numpy() - 1
    template_frame = pd.read_csv(reference / 'response_templates.csv')
    times = template_frame.iloc[:, 0].to_numpy()
    templates = template_frame.iloc[:, 1:].to_numpy().T
    response_count, bins = templates.shape
    states = np.empty((len(trials), checkpoint['config']['model']['state_dim']), dtype=np.float32)
    for folder, take in [('training', train), ('validation', held)]:
        with np.load(source / folder / 'epochs' / f'epoch_{epoch:02d}' / f'{key}_embeddings.npz') as data:
            states[take] = data['trial_latents']
    predictions = np.load(source / 'training' / 'cache' / f'{key}_diagnostic_reconstruction.npy')
    if predictions.shape != (train.sum(), len(units), bins):
        raise ValueError('Prediction shape differs from reference metadata')
    # Reproduce the original response assignments from their training-only curves.
    original_curves = np.stack([predictions[original_contexts[train] == k].mean(0) for k in range(group_count)])
    reproduced = cdist(original_curves.reshape(-1, bins), templates).argmin(1).reshape(group_count, len(units)).T
    np.testing.assert_array_equal(reproduced, original_labels)
    reference_distance = cdist(templates, templates)
    np.fill_diagonal(reference_distance, np.inf)
    nearest_separation = reference_distance.min(1)
    if not np.isfinite(states).all() or not np.isfinite(predictions).all() or (nearest_separation == 0).any():
        raise ValueError('Nonfinite inputs or duplicate reference templates')
    block_ids = trials.loc[train, 'time_segment'].to_numpy()
    blocks = np.unique(block_ids)
    if len(blocks) < 3:
        raise ValueError('Too few recording-time blocks')
    rng = np.random.default_rng(cfg.seed)
    probabilities = np.zeros((len(units), group_count, response_count))
    held_probabilities = np.zeros_like(probabilities)
    template_samples = np.empty((cfg.repeats, response_count, bins))
    one_to_one_template_samples = np.empty_like(template_samples)
    retention_samples = np.empty((cfg.repeats, len(units), group_count), dtype=np.float32)
    one_to_one_retention_samples = np.empty_like(retention_samples)
    trial_retention = np.zeros(len(trials))
    confusion_sum = np.zeros((group_count, group_count))
    template_rows, context_rows, repeat_rows = [], [], []
    output.mkdir(parents=True)
    (output / 'cache').mkdir()
    OmegaConf.save(cfg, output / 'config.yaml')
    print(f'Resampling {len(blocks)} time blocks; {train.sum()} training and {held.sum()} held-out anchor trials.', flush=True)
    for repeat in range(cfg.repeats):
        selected, drawn = resample_blocks(block_ids, rng)
        seed = int(rng.integers(0, 2**31 - 1))
        trial_model = KMeans(n_clusters=group_count, n_init=cfg.kmeans_starts,
                             random_state=seed).fit(states[train][selected])
        new_contexts = trial_model.predict(states)
        curves = np.stack([predictions[selected[new_contexts[train][selected] == k]].mean(0)
                           for k in range(group_count)])
        if not np.isfinite(curves).all():
            raise ValueError(f'Empty/nonfinite context mean in resample {repeat}')
        response_model = KMeans(n_clusters=response_count, n_init=cfg.kmeans_starts,
                                random_state=seed).fit(curves.reshape(-1, bins))
        exact_map, exact_templates, exact_distances = match_templates(templates, response_model.cluster_centers_)
        response_map, matched_templates, distances = identify_families(templates, response_model.cluster_centers_)
        new_labels = response_map[response_model.labels_].reshape(group_count, len(units)).T
        context_map, table, jaccard = context_overlap(original_contexts[train], new_contexts[train], group_count)
        repeat_probabilities = propagate_memberships(table, new_labels, response_count)
        _, held_table, _ = context_overlap(original_contexts[held], new_contexts[held], group_count)
        held_probabilities += propagate_memberships(held_table, new_labels, response_count)
        probabilities += repeat_probabilities
        retention = np.take_along_axis(repeat_probabilities, original_labels[..., None], axis=2)[..., 0]
        retention_samples[repeat] = retention
        template_samples[repeat] = matched_templates
        exact_labels = exact_map[response_model.labels_].reshape(group_count, len(units)).T
        exact_probabilities = propagate_memberships(table, exact_labels, response_count)
        exact_retention = np.take_along_axis(exact_probabilities, original_labels[..., None], axis=2)[..., 0]
        one_to_one_retention_samples[repeat] = exact_retention
        one_to_one_template_samples[repeat] = exact_templates
        trial_retention += context_map[new_contexts] == original_contexts
        aligned_table = np.zeros_like(table)
        aligned_table[:, context_map] = table
        confusion_sum += aligned_table / aligned_table.sum(1, keepdims=True)
        nearest_ref = cdist(response_model.cluster_centers_, templates).argmin(1)
        nearest_counts = np.bincount(nearest_ref, minlength=response_count)
        for k in range(response_count):
            template_rows.append(dict(repeat=repeat + 1, response_group=k + 1,
                relative_displacement=distances[k] / nearest_separation[k],
                rmse=distances[k] / np.sqrt(bins),
                shape_correlation=np.corrcoef(templates[k], matched_templates[k])[0, 1] if nearest_counts[k] else np.nan,
                nearest_candidate_count=nearest_counts[k],
                membership_retention=retention[original_labels == k].mean(),
                one_to_one_relative_displacement=exact_distances[k] / nearest_separation[k],
                one_to_one_membership_retention=exact_retention[original_labels == k].mean()))
        for k in range(group_count):
            context_rows.append(dict(repeat=repeat + 1, context=k + 1, jaccard=jaccard[k],
                trial_retention=aligned_table[k, k] / aligned_table[k].sum(),
                response_retention=retention[:, k].mean()))
        item = dict(repeat=repeat + 1, clustering_seed=seed, unique_blocks=len(np.unique(drawn)),
                    sampled_trials=len(selected), unique_trials=len(np.unique(selected)),
                    trial_ari=adjusted_rand_score(original_contexts[train], new_contexts[train]),
                    heldout_trial_ari=adjusted_rand_score(original_contexts[held], new_contexts[held]),
                    response_retention=retention.mean(), one_to_one_response_retention=exact_retention.mean())
        for block in blocks:
            item[f'block_{block}_copies'] = int((drawn == block).sum())
        repeat_rows.append(item)
        if (repeat + 1) % 20 == 0:
            print(f'{repeat + 1}/{cfg.repeats} resamples: mean response retention {np.mean(retention_samples[:repeat + 1]):.3f}', flush=True)
    probabilities /= cfg.repeats
    held_probabilities /= cfg.repeats
    confusion_sum /= cfg.repeats
    trial_retention /= cfg.repeats
    np.testing.assert_allclose(probabilities.sum(-1), 1, atol=1e-8)
    np.testing.assert_allclose(held_probabilities.sum(-1), 1, atol=1e-8)
    retention = np.take_along_axis(probabilities, original_labels[..., None], axis=2)[..., 0]
    held_retention = np.take_along_axis(held_probabilities, original_labels[..., None], axis=2)[..., 0]
    consensus = probabilities.argmax(-1)
    members = []
    for u, unit in enumerate(units.itertuples()):
        for k in range(group_count):
            item = dict(unit_id=int(unit.id), region=unit.ccf_acronym, cell_type=unit.label,
                        display_rank=int(membership.iloc[u].display_rank), context=k + 1,
                        original_response_group=int(original_labels[u, k] + 1),
                        consensus_response_group=int(consensus[u, k] + 1), retention=retention[u, k],
                        heldout_retention=held_retention[u, k], consensus_support=probabilities[u, k].max(),
                        one_to_one_retention=one_to_one_retention_samples[:, u, k].mean(),
                        meets_retention_threshold=retention[u, k] >= cfg.membership_retention_threshold)
            item.update({f'probability_R{r + 1}': probabilities[u, k, r] for r in range(response_count)})
            members.append(item)
    member_frame = pd.DataFrame(members)
    template_frame = pd.DataFrame(template_rows)
    context_frame = pd.DataFrame(context_rows)
    summaries = []
    for k in range(response_count):
        rows = template_frame[template_frame.response_group == k + 1]
        cells = member_frame[member_frame.original_response_group == k + 1]
        summaries.append(dict(response_group=k + 1, neuron_context_memberships=len(cells),
            median_shape_correlation=rows.shape_correlation.median(),
            median_relative_displacement=rows.relative_displacement.median(),
            near_reference_fraction=(rows.relative_displacement < cfg.template_displacement_threshold).mean(),
            missing_nearest_fraction=(rows.nearest_candidate_count == 0).mean(),
            multiple_nearest_fraction=(rows.nearest_candidate_count > 1).mean(),
            mean_membership_retention=cells.retention.mean(),
            one_to_one_membership_retention=cells.one_to_one_retention.mean(),
            stable_membership_fraction=cells.meets_retention_threshold.mean()))
    summaries = pd.DataFrame(summaries)
    unit_summary = units[['id', 'ccf_acronym', 'label']].rename(columns={'id': 'unit_id'}).copy()
    confident = retention >= cfg.membership_retention_threshold
    unit_summary['stable_contexts'] = confident.sum(1)
    unit_summary['mean_retention'] = retention.mean(1)
    unit_summary['minimum_retention'] = retention.min(1)
    unit_summary['distinct_stable_groups'] = [len(np.unique(original_labels[u, confident[u]])) for u in range(len(units))]
    unit_summary['stable_context_dependent_grouping'] = unit_summary.distinct_stable_groups >= 2
    block_summary = trials.groupby('time_segment').agg(start_minute=('onset_s', lambda s: s.min() / 60),
        end_minute=('onset_s', lambda s: s.max() / 60), trials=('split', 'size'),
        training_trials=('split', lambda s: s.eq('train').sum()))
    block_summary.to_csv(output / 'recording_time_blocks.csv')
    for name, frame in [('template_stability', summaries), ('template_repeats', template_frame),
                        ('context_repeats', context_frame), ('bootstrap_repeats', pd.DataFrame(repeat_rows)),
                        ('neuron_membership_stability', member_frame), ('neuron_stability', unit_summary)]:
        frame.to_csv(output / f'{name}.csv', index=False)
    trials = trials.assign(context_retention=trial_retention)
    trials.to_csv(output / 'trial_membership_stability.csv', index=False)
    np.savez_compressed(output / 'cache' / 'bootstrap_results.npz', template_samples=template_samples,
                        membership_probabilities=probabilities, heldout_membership_probabilities=held_probabilities,
                        retention_samples=retention_samples, trial_confusion=confusion_sum,
                        one_to_one_template_samples=one_to_one_template_samples,
                        one_to_one_retention_samples=one_to_one_retention_samples)
    from src.experiments.reconstruction.conditional_bootstrap_plots import plot_results
    plot_results(cfg, output, trials, units, membership, templates, times, original_labels,
                 template_samples, probabilities, retention, summaries, context_frame,
                 confusion_sum, member_frame, unit_summary)
    print(summaries.to_string(index=False), flush=True)
    print(f'Stable cells: {confident.sum()}/{confident.size}; all-context-stable neurons: {confident.all(1).sum()}; '
          f'stable differing groups: {unit_summary.stable_context_dependent_grouping.sum()}', flush=True)
    print(f'Completed: {output / "index.html"}', flush=True)
