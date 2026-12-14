"""Within-neuron Ward clustering with silhouette-based candidate state selection."""
import base64
import gzip
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


def canonical_labels(labels):
    """Number recurrent states by their first chronological appearance."""
    seen = {}
    return np.array([seen.setdefault(int(label), len(seen)+1) for label in labels], dtype=np.uint8)


def episode_ids(labels):
    return np.cumsum(np.r_[True, labels[1:] != labels[:-1]])


def ward_dispersion(tree, n, maximum):
    # Ward height squared / 2 is the increase in within-cluster sum of squares.
    cumulative = np.r_[0., np.cumsum(tree[:, 2]**2/2)]
    return cumulative[n-np.arange(1, maximum+1)]


def gap_choice(gap, error):
    supported = np.flatnonzero(gap[:-1] >= gap[1:]-error[1:])
    return int(supported[0]+1) if len(supported) else len(gap)


def average_latent_neighbors(vectors, neighbors, metric):
    """Average each original vector with distinct other-trial neighbors, once."""
    vectors = np.asarray(vectors, dtype=float)
    if metric not in ('cosine', 'euclidean') or not 0 < neighbors < len(vectors):
        raise ValueError('Require cosine/Euclidean distance and 1 <= neighbors < trials.')
    distances = squareform(pdist(vectors, metric=metric))
    if not np.isfinite(distances).all():
        raise ValueError('Invalid latent distances for neighborhood averaging.')
    np.fill_diagonal(distances, np.inf)
    indices = np.argsort(distances, axis=1, kind='stable')[:, :neighbors]
    averaged = (vectors + vectors[indices].sum(axis=1))/(neighbors+1)
    return averaged, indices


def partition_silhouettes(distance, partitions):
    scores=[]
    for labels in partitions:
        unique=np.unique(labels)
        if len(unique)==1:
            scores.append(0.)
            continue
        membership=(labels[:,None]==unique[None]).astype(float)
        sizes=membership.sum(0)
        sums=distance@membership
        own=np.argmax(membership,axis=1)
        within=sums[np.arange(len(labels)),own]/np.maximum(sizes[own]-1,1)
        means=sums/sizes
        means[np.arange(len(labels)),own]=np.inf
        between=means.min(1)
        score=np.divide(between-within,np.maximum(between,within),out=np.zeros(len(labels)),where=np.maximum(between,within)>0)
        score[sizes[own]==1]=0
        scores.append(float(score.mean()))
    return np.array(scores)


@torch.inference_mode()
def fit_states(vectors, maximum, references, seed, device, metric='cosine'):
    vectors=vectors.astype(float)
    if metric not in ('cosine', 'euclidean'):
        raise ValueError(f'Unsupported state distance: {metric}')
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (metric == 'cosine' and np.any(norms <= 0)):
        raise ValueError('Cannot calculate the selected distance for invalid joint vectors.')
    coordinates = vectors/norms if metric == 'cosine' else vectors
    condensed = pdist(coordinates, metric='euclidean')
    similarity = np.clip(coordinates @ coordinates.T, -1, 1) if metric == 'cosine' else squareform(condensed)
    np.fill_diagonal(similarity, 1 if metric == 'cosine' else 0)
    tree = linkage(condensed, method='ward')
    maximum = min(maximum, len(vectors)-1)
    partitions = np.stack([canonical_labels(x) for x in cut_tree(tree, n_clusters=np.arange(1, maximum+1)).T])
    dispersion = ward_dispersion(tree, len(vectors), maximum)
    scores=partition_silhouettes(squareform(condensed),partitions)
    if dispersion[0] < 1e-12:
        return similarity, partitions, 1, np.zeros(maximum), np.zeros(maximum), scores, 0., 1
    x = torch.tensor(coordinates, dtype=torch.float32, device=device)
    x -= x.mean(0)
    u, singular, _ = torch.linalg.svd(x, full_matrices=False)
    projected = u*singular
    low, high = projected.min(0).values, projected.max(0).values
    generator = torch.Generator(device=device).manual_seed(seed)
    logs, null_best = [], []
    upper = np.triu_indices(len(vectors), 1)
    for start in range(0, references, 5):
        batch = min(5, references-start)
        reference = low + torch.rand((batch, *projected.shape), device=device, generator=generator)*(high-low)
        norm = reference.square().sum(-1)
        distances = (norm[:, :, None]+norm[:, None, :]-2*reference@reference.transpose(1, 2)).clamp_min_(0).sqrt_().cpu().numpy()
        for distance in distances:
            np.fill_diagonal(distance,0)
            null_tree = linkage(distance[upper], method='ward')
            logs.append(np.log(np.maximum(ward_dispersion(null_tree, len(vectors), maximum), 1e-30)))
            null_labels=cut_tree(null_tree,n_clusters=np.arange(1,maximum+1)).T
            null_best.append(float(partition_silhouettes(distance,null_labels)[1:].max()))
    logs = np.stack(logs)
    gap = logs.mean(0)-np.log(np.maximum(dispersion, 1e-30))
    error = logs.std(0, ddof=1)*np.sqrt(1+1/references)
    null_threshold=float(np.quantile(null_best,.95))
    selected=int(np.argmax(scores[1:])+2) if scores[1:].max()>null_threshold else 1
    return similarity, partitions, selected, gap, error, scores, null_threshold, gap_choice(gap,error)


def run_preview(cfg):
    """Fit and render one neuron's full-session states in the chosen geometry."""
    from src.experiments.reconstruction.neuron_state_gallery import preview
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.cpu_threads)
    threadpool_limits(limits=cfg.cpu_threads)
    checkpoint = load_checkpoint(source/'checkpoint_best.pt')
    directory = source/'recordings'/checkpoint['recording']
    units, trials = pd.read_csv(directory/'units.csv'), pd.read_csv(directory/'trials.csv')
    indices = np.flatnonzero(units.id.eq(cfg.preview_unit))
    if len(indices) != 1:
        raise ValueError(f'Expected one matching unit: {cfg.preview_unit}')
    index = int(indices[0])
    static, trial_codes = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, static, trial_codes, cfg)
    order = np.argsort(trials.onset_s.to_numpy(), kind='stable')
    trials = trials.iloc[order].reset_index(drop=True)
    metric = cfg.get('metric', 'cosine')
    vectors = joint[order, index]
    neighbors = cfg.get('latent_neighbors', 0)
    limits = None
    if neighbors:
        original_distance = squareform(pdist(vectors.astype(float), metric=metric))
        vectors, indices = average_latent_neighbors(vectors, neighbors, metric)
        # Keep the original matrix's scale so averaging cannot change contrast via autoscaling.
        if metric == 'cosine':
            limits = (min((1-original_distance).min(), (1-squareform(pdist(vectors, metric='cosine'))).min()), 1.)
        else:
            limits = (0., max(original_distance.max(), pdist(vectors).max()))
        neighbor_trials = trials.stored_trial_index.to_numpy()[indices]+1
        pd.DataFrame(dict(trial=np.repeat(trials.stored_trial_index.to_numpy()+1, neighbors),
                          neighbor_rank=np.tile(np.arange(1, neighbors+1), len(trials)),
                          neighbor_trial=neighbor_trials.ravel())).to_csv(output/'latent_neighbors.csv', index=False)
    matrix, partitions, selected, gap, error, scores, threshold, gap_k = fit_states(
        vectors, cfg.max_states, cfg.gap_references, cfg.seed+cfg.preview_unit, cfg.device, metric)
    with np.load(source/'cache'/f'{checkpoint["recording"]}.npz') as data:
        counts = data['counts'][order, index].reshape(len(trials), 35, 5).sum(-1)
    labels = partitions[selected-1]
    preview(output, units.iloc[index], trials, counts, matrix, labels, cfg, metric=metric, similarity_limits=limits)
    pd.DataFrame(dict(trial=trials.stored_trial_index+1, state=labels)).to_csv(output/'trial_states.csv', index=False)
    pd.DataFrame(dict(k=np.arange(1, len(scores)+1), silhouette=scores, gap=gap,
                     standard_error=error)).to_csv(output/'state_scores.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    print(dict(unit=cfg.preview_unit, metric=metric, epoch=checkpoint['epoch'], states=selected,
               silhouette=float(scores[selected-1]), null_threshold=threshold,
               state_sizes=np.bincount(labels)[1:].tolist(), matrix_min=float(matrix.min()),
               matrix_max=float(matrix.max())), flush=True)
    print((output/f'unit_{cfg.preview_unit}_preview.png').resolve(), flush=True)


def run(cfg):
    from src.experiments.reconstruction.neuron_state_gallery import write_gallery, preview
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.cpu_threads)
    threadpool_limits(limits=cfg.cpu_threads)
    checkpoint = load_checkpoint(source/'checkpoint_best.pt')
    directory = source/'recordings'/checkpoint['recording']
    units, trials = pd.read_csv(directory/'units.csv'), pd.read_csv(directory/'trials.csv')
    static, trial_codes = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, static, trial_codes, cfg)
    order = np.argsort(trials.onset_s.to_numpy(), kind='stable')
    trials = trials.iloc[order].reset_index(drop=True)
    joint = joint[order]
    with np.load(source/'cache'/f'{checkpoint["recording"]}.npz') as data:
        counts = data['counts'][order].reshape(len(trials), len(units), 35, 5).sum(-1)
    if not (checkpoint['config']['data']['response_start_s'] == -.5 and checkpoint['config']['data']['response_stop_s'] == 3):
        raise ValueError('This gallery expects the agreed -0.5 to +3s window.')
    config = OmegaConf.create(OmegaConf.to_container(cfg))
    config.method = 'Within each neuron: cosine similarity of all original 256D joint representations. Ward clustering on Euclidean chord distance sqrt(2*(1-cosine)); no temporal constraint. Default K maximizes full-matrix silhouette for K=2..10 only if above the 95th percentile of the maximum silhouette across K for 20 uniform references in the full PCA-rotated bounding box; otherwise K=1. This is an exploratory geometric reference, not a calibrated biological significance test or state-count confidence interval. No PCA dimensions discarded. Gap statistic is retained as a diagnostic: its initial first-one-SE selection reached the 10-state limit in 313/318 neurons and did not identify a useful coarse stopping point. Candidate states, not proof of discrete biological states. Labels ordered by first appearance. Filters never refit. Borders mark visits in the full chronological trial sequence, including gaps hidden by condition filters. Observed 100-ms counts; default centered 5-trial display average within condition, truncated at ends. State curves use original unaveraged counts from selected trials. Similarity display quantized to 256 levels per neuron; all clustering uses full precision. Latents and state selection use the full recording.'
    OmegaConf.save(config, output/'config.yaml')
    trial_metadata = dict(trial=(trials.stored_trial_index+1).tolist(), condition=trials.condition.tolist(),
                         minute=(trials.onset_s/60).round(4).tolist())
    records, statistics, gap_rows, assignments, visits = [], [], [], [], []
    lower = np.tril_indices(len(trials))
    started = time.monotonic()
    for n, unit in units.iterrows():
        similarity, partitions, selected, gap, error, silhouettes, threshold, gap_k = fit_states(joint[:, n], cfg.max_states,
            cfg.gap_references, cfg.seed+int(unit.id), cfg.device)
        labels = partitions[selected-1]
        episodes = episode_ids(labels)
        minimum = float(similarity.min())
        quantized = np.rint((similarity[lower]-minimum)/max(1-minimum, 1e-12)*255).clip(0,255).astype(np.uint8)
        payload = dict(sim=base64.b64encode(quantized.tobytes()).decode(), counts=counts[:,n].astype(int).tolist(),
                       labels=partitions.tolist(), gap=gap.tolist(), error=error.tolist(),silhouettes=silhouettes.tolist())
        packed = base64.b64encode(gzip.compress(json.dumps(payload,separators=(',',':')).encode(), mtime=0)).decode()
        record = dict(id=int(unit.id), region=str(unit.ccf_acronym), cell='Untagged' if unit.label=='Unlabeled' else str(unit.label),
                      k=selected, visits=int(episodes[-1]), minimum=minimum, silhouette=float(silhouettes[selected-1]),
                      null_threshold=threshold,gap_k=gap_k,payload=packed)
        records.append(record)
        statistics.append({key:value for key,value in record.items() if key!='payload'})
        gap_rows.extend(dict(unit_id=int(unit.id), k=k+1, gap=float(gap[k]), standard_error=float(error[k]),silhouette=float(silhouettes[k]),null_threshold=threshold) for k in range(len(gap)))
        assignments.extend(dict(unit_id=int(unit.id), trial=int(trials.iloc[t].stored_trial_index)+1,
            state=int(labels[t]), episode=int(episodes[t]), **{f'k{k+1}':int(partitions[k,t]) for k in range(len(partitions))}) for t in range(len(trials)))
        for episode in np.unique(episodes):
            ix=np.flatnonzero(episodes==episode)
            visits.append(dict(unit_id=int(unit.id), episode=int(episode), state=int(labels[ix[0]]), trials=len(ix),
                first_trial=int(trial_metadata['trial'][ix[0]]), last_trial=int(trial_metadata['trial'][ix[-1]]),
                first_minute=float(trial_metadata['minute'][ix[0]]), last_minute=float(trial_metadata['minute'][ix[-1]])))
        if int(unit.id)==cfg.preview_unit:
            preview(output, unit, trials, counts[:,n], similarity, labels, cfg)
        if (n+1)%20==0 or n==len(units)-1:
            print(f'{n+1}/{len(units)} neurons · {time.monotonic()-started:.0f}s · states so far: '+str(pd.Series([r['k'] for r in records]).value_counts().sort_index().to_dict()), flush=True)
    for name, rows in [('neurons',statistics), ('state_count_scores',gap_rows), ('trial_states',assignments), ('state_visits',visits)]:
        pd.DataFrame(rows).to_csv(output/f'{name}.csv',index=False)
    write_gallery(output, records, trial_metadata, cfg)
    print(str((output/'index.html').resolve()), flush=True)
