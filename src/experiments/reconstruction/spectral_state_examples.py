"""Apply fixed spectral-state settings to prespecified neuron examples."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from umap import UMAP

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.condition_neuron_states import CONDITIONS, condition_groups, plot_preview
from src.experiments.reconstruction.condition_state_comparison import (
    cluster_matrix, cosine_distance, excluded_templates)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    if cfg.metric != 'cosine' or cfg.trials_per_group < 1:
        raise ValueError('Expected cosine similarity and positive trial-group size')
    if len(set(cfg.unit_ids)) != len(cfg.unit_ids):
        raise ValueError('Repeated neuron IDs')
    torch.set_num_threads(cfg.cpu_threads)
    threadpool_limits(cfg.cpu_threads)
    checkpoint = load_checkpoint(source/'checkpoint_best.pt')
    directory = source/'recordings'/checkpoint['recording']
    units, trials = pd.read_csv(directory/'units.csv'), pd.read_csv(directory/'trials.csv')
    if not set(cfg.unit_ids).issubset(set(units.id)):
        raise ValueError('Requested neurons absent from checkpoint metadata')
    data_cfg = checkpoint['config']['data']
    if data_cfg['response_start_s'] != -.5 or data_cfg['response_stop_s'] != 3:
        raise ValueError('Expected the -0.5 to +3-second response window')
    static, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, static, states, cfg)
    order = np.argsort(trials.onset_s.to_numpy(), kind='stable')
    trials = trials.iloc[order].reset_index(drop=True)
    joint = joint[order]
    with np.load(source/'cache'/f'{checkpoint["recording"]}.npz') as data:
        counts = data['counts'][order].reshape(len(trials), len(units), 35, 5).sum(-1).astype(float)
    groups_by_condition = {c: condition_groups(trials, c, cfg.trials_per_group) for c in CONDITIONS}
    covered = np.concatenate([g for groups in groups_by_condition.values() for g in groups])
    np.testing.assert_array_equal(np.sort(covered), np.arange(len(trials)))
    assignments, projections, summary = [], [], []
    for unit_id in cfg.unit_ids:
        unit_index = int(np.flatnonzero(units.id.eq(unit_id))[0])
        unit = units.iloc[unit_index]
        results = []
        for condition in CONDITIONS:
            groups = groups_by_condition[condition]
            k = int(cfg.state_counts[condition])
            if not 1 < k < len(groups):
                raise ValueError('State count must be between 2 and number of groups minus one')
            weights = np.array([len(g) for g in groups])
            observed = np.stack([counts[g, unit_index].mean(0) for g in groups])
            vectors = np.stack([joint[g, unit_index].mean(0) for g in groups])
            distance = cosine_distance(vectors)
            bandwidth = float(np.median(distance[np.triu_indices(len(groups), 1)]))
            if bandwidth <= 0:
                raise ValueError(f'Degenerate geometry for unit {unit_id}, {condition}')
            labels = cluster_matrix(distance, [k], ['spectral'], bandwidth, cfg.seed)['spectral', k]
            _, templates, _ = excluded_templates(observed, weights, labels)
            sizes = [int(weights[labels==label].sum()) for label in np.unique(labels)]
            coordinates = UMAP(n_components=2, metric='cosine',
                n_neighbors=min(cfg.umap.neighbors, len(groups)-1), min_dist=cfg.umap.min_dist,
                n_epochs=cfg.umap.epochs, random_state=cfg.seed, n_jobs=1).fit_transform(vectors)
            if not np.isfinite(coordinates).all():
                raise ValueError('Nonfinite UMAP coordinates')
            for group_index, (group, label, point) in enumerate(zip(groups, labels, coordinates), 1):
                projections.append(dict(unit_id=int(unit_id), condition=condition, group=group_index,
                    state=int(label), umap_1=float(point[0]), umap_2=float(point[1]), trials=len(group)))
                for t in group:
                    assignments.append(dict(unit_id=int(unit_id), condition=condition, group=group_index,
                        trial=int(trials.iloc[t].stored_trial_index)+1, minute=float(trials.iloc[t].onset_s/60),
                        state=int(label)))
            for label, size in zip(np.unique(labels), sizes):
                summary.append(dict(unit_id=int(unit_id), region=unit.ccf_acronym, cell_type=unit.label,
                    condition=condition, state=int(label), states=k, groups=int((labels==label).sum()),
                    trials=size, spectral_bandwidth=bandwidth))
                chosen = np.concatenate([g for g, state in zip(groups, labels) if state==label])
                np.testing.assert_allclose(templates[int(label)], counts[chosen, unit_index].mean(0), atol=1e-12)
            results.append(dict(condition=condition, counts=observed, similarity=1-distance,
                labels=labels, k=k, curves=list(templates.values()), state_sizes=sizes, umap=coordinates))
        plot_preview(output, unit, results, cfg)
        print(f'Unit {unit_id} · {unit.ccf_acronym} · {unit.label}: four panels saved', flush=True)
    frame = pd.DataFrame(assignments)
    if len(frame) != len(cfg.unit_ids)*len(trials) or frame.duplicated(['unit_id', 'trial']).any():
        raise ValueError('Incomplete or duplicated trial assignments')
    frame.to_csv(output/'trial_assignments.csv', index=False)
    pd.DataFrame(projections).to_csv(output/'umap_coordinates.csv', index=False)
    pd.DataFrame(summary).to_csv(output/'state_sizes.csv', index=False)
    cfg.method = ('Prespecified examples: prior units 132, 136, 386 plus unit 211, the lowest-ID CP D1 neuron. '
        'No selection by cluster quality. Same non-repulsion December 10 checkpoint; disjoint chronological '
        'three-trial groups within condition, final partial group retained. Spectral affinity '
        'exp(-cosine_distance/median_offdiagonal_distance), zero diagonal, cluster_qr assignment. '
        'Counts fixed at 2/2/2/3 to match unit 159, not inferred or validated for each neuron. '
        'State curves average observed 100-ms counts with equal original-trial weights. UMAP fitted '
        'separately per neuron and condition on full-dimensional group means, no state-label supervision. '
        'State numbers and colors are local to each neuron/condition; UMAP axes are not aligned. '
        'Shared activity scale within each neuron, not across neurons. No temporal smoothing.')
    OmegaConf.save(cfg, output/'config.yaml')
    print(output.resolve(), flush=True)
