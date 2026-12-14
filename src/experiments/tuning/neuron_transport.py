"""Weighted, quantized optimal transport of neuron state distributions."""
from functools import lru_cache
from pathlib import Path
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed, parallel_config
from omegaconf import OmegaConf
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import eye, kron, vstack
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import selected_units
from src.models.population_forecast import PopulationForecastNuCLR


def extract(cfg, neurons, cache):
    """Keep all trained context units, exporting selected neurons in every full window."""
    saved = torch.load(cfg.checkpoint, map_location='cpu', weights_only=False)
    training = OmegaConf.create(saved['config'])
    duration = training.model.time_bins * training.bin_size_s
    with Recording(cfg.recording) as recording:
        _, context = selected_units(recording, training.regions, training.sorting)
        expected = saved['recordings'][recording.info['id']]
        if recording.identity != expected['source_identity'] or context.source_unit_row.to_list() != expected['source_unit_rows']:
            raise ValueError('Recording or context units differ from the checkpoint')
        indices = pd.Series(np.arange(len(context)), index=context.id).loc[neurons.unit_id].to_numpy()
        np.testing.assert_array_equal(context.ccf_acronym.to_numpy()[indices], neurons.region)
        task = cfg.domain == 'task'
        intervals = recording.intervals('pre_opto' if task else cfg.domain, buffer_s=cfg.buffer_s)
        task_signature = {}
        if task:
            source = Path(cfg.task_source)
            provenance = OmegaConf.load(source / 'cache/extraction.yaml')
            if provenance.source_identity != recording.identity or provenance.checkpoint_sha256 != sha256(Path(cfg.checkpoint)):
                raise ValueError('Task trial source differs from the recording or checkpoint')
            trials = pd.read_csv(source / 'trials.csv').sort_values('goCue_start_time')
            if duration != 1 or trials.stored_trial_index.duplicated().any() or not trials.usable.all():
                raise ValueError('Expected unique usable trials and one-second contexts')
            # This legacy trial table stores elapsed seconds, unlike the raw recording reader.
            cues = trials.goCue_start_time.to_numpy() + float(recording.info['clock']['origin_s'])
            np.testing.assert_allclose(recording.trials.iloc[trials.stored_trial_index].goCue_start_time,
                                       cues, rtol=0, atol=1e-7)
            starts = (cues[:, None] + np.array([-1., 0.])).ravel()
            supported = ((starts[:, None] >= intervals[None, :, 0]) &
                         (starts[:, None] + duration <= intervals[None, :, 1])).any(axis=1)
            if not supported.all() or np.any(starts[1:] < starts[:-1] + duration - 1e-8):
                raise ValueError('Task windows overlap or extend outside pre-optotagging support')
            task_signature = dict(task_trials=len(trials), task_source=str(source),
                                  task_trials_sha256=sha256(source / 'trials.csv'),
                                  cue_window_s=[-1., 1.], trial_selection='usable left/right choice trials with known reward')
        else:
            starts = np.concatenate([a + np.arange(int(np.floor((b-a)/duration))) * duration for a, b in intervals])
        if len(starts) <= cfg.validation_representatives:
            raise ValueError('Too few complete recording windows')
        signature = dict(checkpoint_sha256=sha256(Path(cfg.checkpoint)), source_identity=recording.identity,
                         context_unit_rows=context.source_unit_row.to_list(), unit_id=neurons.unit_id.to_list(),
                         intervals=intervals.tolist(), windows=len(starts), duration_s=float(duration),
                         preprocessing='L2-normalized trained 128D embeddings; all windows including silence',
                         domain=str(cfg.domain), buffer_s=float(cfg.buffer_s), **task_signature)
        target = cache / ('task_window_embeddings.npy' if task else 'full_recording_embeddings.npy')
        if (cache / 'extraction.yaml').exists():
            if OmegaConf.to_container(OmegaConf.load(cache / 'extraction.yaml')) != signature:
                raise ValueError('Cached extraction settings differ')
            values = np.load(target, mmap_mode='r')
            if values.shape != (len(neurons), len(starts), training.model.dim):
                raise ValueError('Cached embedding shape differs')
            return values, pd.read_csv(cache / 'window_support.csv'), signature
        edges = starts[:, None] + np.arange(training.model.time_bins + 1) * training.bin_size_s
        counts = np.empty((len(starts), len(context), training.model.time_bins), dtype=np.uint16)
        for j, unit in enumerate(context.itertuples()):
            spikes = recording.spikes(int(unit.source_unit_row), edges[0, 0], edges[-1, -1])
            values = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1)
            if values.max(initial=0) > np.iinfo(np.uint16).max:
                raise ValueError('Spike-count overflow')
            counts[:, j] = values
    model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
    model.load_state_dict(saved['model'], strict=True)
    partial = target.with_suffix('.partial.npy')
    values = np.lib.format.open_memmap(partial, mode='w+', dtype='float32',
                                       shape=(len(neurons), len(starts), training.model.dim))
    print(f'Encoding {len(starts)} nonoverlapping {duration:g}-s windows; {len(neurons)} target / {len(context)} context units.', flush=True)
    last_report = time.monotonic()
    with torch.inference_mode():
        for first in range(0, len(starts), cfg.batch_size):
            stop = min(first + cfg.batch_size, len(starts))
            batch = torch.as_tensor(counts[first:stop], dtype=torch.float32, device=cfg.device)
            encoded = model(batch).embedding[:, indices]
            norms = encoded.norm(dim=-1, keepdim=True)
            if not torch.isfinite(encoded).all() or (norms == 0).any():
                raise ValueError('Invalid encoded states')
            values[:, first:stop] = (encoded / norms).cpu().numpy().transpose(1, 0, 2)
            if time.monotonic() - last_report > 20:
                print(f'Encoding {stop}/{len(starts)} windows', flush=True)
                last_report = time.monotonic()
    values.flush()
    del values, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    partial.replace(target)
    active = counts[:, indices].sum(-1) > 0
    support = neurons[['unit_id', 'region']].copy()
    support['total_windows'] = len(starts)
    support['active_windows'] = active.sum(0)
    support['silent_fraction'] = 1 - active.mean(0)
    support.to_csv(cache / 'window_support.csv', index=False)
    windows = pd.DataFrame({'start_s': starts, 'end_s': starts+duration})
    if task:
        windows['stored_trial_index'] = np.repeat(trials.stored_trial_index.to_numpy(), 2)
        windows['phase'] = np.tile(['pre_cue', 'post_cue'], len(trials))
    windows.to_csv(cache / 'windows.csv', index=False)
    OmegaConf.save(OmegaConf.create(signature), cache / 'extraction.yaml')
    return np.load(target, mmap_mode='r'), support, signature


def quantize(values, k, cfg):
    """Spherical k-means per neuron, with occupancy weights from every time window."""
    centers = np.zeros((len(values), k, values.shape[-1]), dtype=np.float64)
    weights = np.zeros((len(values), k), dtype=np.float64)
    errors = np.zeros(len(values))
    rng = np.random.default_rng(cfg.seed)
    with torch.inference_mode():
        for first in range(0, len(values), cfg.clustering_batch_size):
            stop = min(first + cfg.clustering_batch_size, len(values))
            x = torch.as_tensor(np.array(values[first:stop]), device=cfg.device)
            batch, windows, dimension = x.shape
            prototypes = torch.empty((batch, k, dimension), device=cfg.device)
            # Farthest-first initialization covers rare states as well as silence.
            indices = torch.as_tensor(rng.integers(windows, size=batch), device=cfg.device)
            nearest = torch.full((batch, windows), float('inf'), device=cfg.device)
            arange = torch.arange(batch, device=cfg.device)
            for j in range(k):
                prototypes[:, j] = x[arange, indices]
                distance = 1 - torch.bmm(x, prototypes[:, j, :, None]).squeeze(-1)
                nearest = torch.minimum(nearest, distance)
                indices = nearest.argmax(dim=1)
            previous = None
            for iteration in range(cfg.clustering_iterations):
                similarity = torch.bmm(x, prototypes.transpose(1, 2))
                labels = similarity.argmax(dim=2)
                if previous is not None and torch.equal(labels, previous):
                    break
                previous = labels
                sums = torch.zeros_like(prototypes)
                sums.scatter_add_(1, labels[:, :, None].expand(-1, -1, dimension), x)
                norms = sums.norm(dim=2, keepdim=True)
                prototypes = torch.where(norms > 0, sums / norms.clamp_min(1e-12), prototypes)
            similarity = torch.bmm(x, prototypes.transpose(1, 2))
            nearest, labels = similarity.max(dim=2)
            occupancy = torch.zeros((batch, k), dtype=torch.float64, device=cfg.device)
            occupancy.scatter_add_(1, labels, torch.ones_like(labels, dtype=torch.float64))
            centers[first:stop] = prototypes.cpu().numpy()
            weights[first:stop] = (occupancy / windows).cpu().numpy()
            errors[first:stop] = (1-nearest).clamp_min(0).mean(1).cpu().numpy()
            print(f'{k} representatives: {stop}/{len(values)} neurons', flush=True)
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-12)
    return centers, weights, errors


@lru_cache(maxsize=256)
def transport_constraints(n, m):
    return vstack([kron(eye(n), np.ones((1, m))), kron(np.ones((1, n)), eye(m))], format='csr')[:-1]


def transport_distance(left, a, right, b, metric='cosine'):
    keep_a, keep_b = a > 0, b > 0
    left, right, a, b = left[keep_a], right[keep_b], a[keep_a], b[keep_b]
    if metric == 'cosine':
        cost = np.clip(1 - left @ right.T, 0, 2)
    elif metric == 'euclidean':
        cost = cdist(left, right, metric='euclidean')
    else:
        raise ValueError(f'Unknown transport cost: {metric}')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*', category=OptimizeWarning)
        solved = linprog(cost.ravel(), A_eq=transport_constraints(len(a), len(b)), b_eq=np.r_[a, b][:-1],
                         bounds=(0, None), method='highs', options={'threads': 1, 'primal_feasibility_tolerance': 1e-9,
                                                                  'dual_feasibility_tolerance': 1e-9})
    if not solved.success:
        raise RuntimeError(solved.message)
    plan = solved.x.reshape(len(a), len(b))
    residual = max(abs(plan.sum(1) - a).max(), abs(plan.sum(0) - b).max())
    if residual > 1e-7 or solved.fun < -1e-8:
        raise ValueError(f'Invalid transport plan; mass residual={residual}')
    return max(0., float(solved.fun)), residual


def solve_pair(i, j, centers, weights, metric):
    distance, residual = transport_distance(centers[i], weights[i], centers[j], weights[j], metric)
    return i, j, distance, residual


def pairwise_transport(centers, weights, cfg, cache):
    n = len(centers)
    matrix = np.zeros((n, n), dtype=float)
    pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
    maximum_residual = 0.
    print(f'Solving {len(pairs):,} exact weighted transport problems on compressed distributions.', flush=True)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        answers = Parallel(n_jobs=cfg.workers, return_as='generator_unordered', batch_size=32,
                           temp_folder=str(cache / 'parallel'))(
            delayed(solve_pair)(i, j, centers, weights, cfg.get('metric', 'cosine')) for i, j in pairs)
        for done, (i, j, distance, residual) in enumerate(answers, 1):
            matrix[i, j] = matrix[j, i] = distance
            maximum_residual = max(maximum_residual, residual)
            if done % 5000 == 0:
                print(f'Transport {done:,}/{len(pairs):,} pairs', flush=True)
    return matrix, maximum_residual


def plot_matrix(matrix, neurons, signature, cfg, output):
    metric = cfg.get('metric', 'cosine')
    split = int(neurons.region.eq('ACB').sum())
    n = len(neurons)
    fig = plt.figure(figsize=(10.8, 10))
    grid = fig.add_gridspec(2, 3, width_ratios=[.025, 1, .04], height_ratios=[.025, 1],
                            left=.13, right=.9, bottom=.17, top=.85, wspace=.07, hspace=.04)
    ax = fig.add_subplot(grid[1, 1])
    limit = matrix.max()
    image = ax.imshow(matrix, cmap='magma', vmin=0, vmax=limit, interpolation='nearest')
    ax.axhline(split-.5, color='white', lw=1)
    ax.axvline(split-.5, color='white', lw=1)
    centers = [(split-1)/2, (split+n-1)/2]
    labels = [f'ACB ({split})', f'CP ({n-split})']
    ax.set(xticks=centers, yticks=centers, xticklabels=labels, yticklabels=labels,
           xlabel='Neuron · grouped by region, then unit ID', ylabel='Neuron')
    palette = ListedColormap(['#334b62', '#c99419'])
    region = neurons.region.eq('CP').to_numpy().astype(int)
    for position, colors in [(grid[0, 1], region[None, :])]:
        strip = fig.add_subplot(position)
        strip.imshow(colors, cmap=palette, vmin=0, vmax=1, aspect='auto', interpolation='nearest')
        strip.axis('off')
    bar = fig.colorbar(image, cax=fig.add_subplot(grid[1, 2]))
    bar.set_label(f'Optimal-transport {metric} cost · lower = more similar')
    fig.canvas.draw()
    position = ax.get_position()
    strip.set_position([position.x0, position.y1 + .012, position.width, .014])
    task = signature['domain'] == 'task'
    scope = 'Task-window' if task else 'Full-recording'
    fig.suptitle(f'{scope} neuron-state distance\n{metric.capitalize()}-cost optimal transport · {n} neurons', fontsize=18, y=.96)
    seconds = signature['windows'] * signature['duration_s']
    support = (f'{signature["task_trials"]} choice trials · −1 to +1 s around cue · {seconds/60:.2f} min of task windows'
               if task else f'{seconds/60:.2f} min before optotagging · {signature["windows"]:,} consecutive one-second windows')
    fig.text(.13, .035, f'{support} · silence included.\n'
             f'Each window has equal mass. Distributions compressed to up to {cfg.representatives} weighted states per neuron.\n'
             f'Exact transport on compressed distributions; {metric} cost on L2-normalized embeddings.\n'
             'Matching is independent of temporal order. Three-second pre-optotagging buffer.', fontsize=10)
    fig.savefig(output / 'neuron_transport_distance.png', dpi=180, facecolor='white')
    plt.close(fig)


def plot_comparison(matrix, neurons, signature, cfg, output):
    reference = Path(cfg.comparison)
    reference_cfg = OmegaConf.load(reference / 'config.yaml')
    metric = cfg.get('metric', 'cosine')
    previous_metric = reference_cfg.get('metric', 'cosine')
    compare_metrics = metric != previous_metric
    previous = pd.read_csv(reference / 'neuron_transport_distance.csv', index_col=0)
    np.testing.assert_array_equal(previous.index.astype(str), neurons.unit_id.astype(str))
    np.testing.assert_array_equal(previous.columns.astype(str), neurons.unit_id.astype(str))
    full = previous.to_numpy()
    split, n = int(neurons.region.eq('ACB').sum()), len(neurons)
    ticks = [(split-1)/2, (split+n-1)/2]
    labels = [f'ACB ({split})', f'CP ({n-split})']
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
    fig.subplots_adjust(left=.06, right=.94 if compare_metrics else .88, bottom=.15, top=.87,
                        wspace=.28 if compare_metrics else .17)
    titles = ([f'{previous_metric.capitalize()} cost', f'{metric.capitalize()} cost'] if compare_metrics else
              ['Full pre-optotagging recording', 'Task windows: −1 to +1 s around cue'])
    for ax, values, title in zip(axes, [full, matrix],
                                 titles):
        image = ax.imshow(values, cmap='magma', vmin=0, vmax=values.max() if compare_metrics else max(full.max(), matrix.max()), interpolation='nearest')
        ax.axhline(split-.5, color='white', lw=.8)
        ax.axvline(split-.5, color='white', lw=.8)
        ax.set(xticks=ticks, yticks=ticks, xticklabels=labels, yticklabels=labels, title=title, xlabel='Neuron')
        if compare_metrics:
            fig.colorbar(image, ax=ax, fraction=.046, pad=.03).set_label('OT distance · lower = more similar')
    axes[0].set_ylabel('Neuron')
    if not compare_metrics:
        bar = fig.colorbar(image, cax=fig.add_axes([.9, .23, .016, .57]))
        bar.set_label(f'Optimal-transport {metric} cost · lower = more similar')
    title = ('Task-window transport: cosine versus Euclidean cost' if compare_metrics else
             'Does restricting to task windows change neuron similarity?')
    fig.suptitle(title, fontsize=18, y=.97)
    scale_note = 'separate color scales' if compare_metrics else 'same color scale'
    fig.text(.06, .045, f'Same {n} neurons and ordering; {scale_note}. Task: {signature["task_trials"]} choice trials, '
             f'{signature["windows"]:,} one-second windows; silence retained.\n'
             f'Both: L2-normalized embeddings, {cfg.representatives} weighted states per neuron; matching ignores temporal order.', fontsize=11)
    name = 'cosine_vs_euclidean' if compare_metrics else 'full_vs_task'
    fig.savefig(output / f'{name}_transport.png', dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    summaries = pd.concat([pd.read_csv(reference / 'region_distance_summary.csv').assign(scope=previous_metric if compare_metrics else 'full'),
                           pd.read_csv(output / 'region_distance_summary.csv').assign(scope=metric if compare_metrics else 'task')])
    summaries.to_csv(output / f'{name}_summary.csv', index=False)
    upper = np.triu_indices(n, 1)
    print(f'{name} distance Spearman: {spearmanr(full[upper], matrix[upper]).statistic:.6f}', flush=True)


def run(cfg):
    torch.set_num_threads(cfg.cpu_threads)
    if cfg.get('metric', 'cosine') not in ['cosine', 'euclidean']:
        raise ValueError('Expected cosine or euclidean transport cost')
    if min(cfg.batch_size, cfg.workers, cfg.clustering_iterations, cfg.clustering_batch_size) < 1:
        raise ValueError('Batch sizes, workers and iterations must be positive')
    if not 2 <= cfg.representatives < cfg.validation_representatives or cfg.validation_pairs_per_group < 1:
        raise ValueError('Require larger validation resolution and positive validation pair count')
    output = Path(cfg.output)
    cache = output / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    neurons = pd.read_csv(cfg.neurons)[['unit_id', 'region']]
    if neurons.unit_id.duplicated().any() or not neurons.region.isin(['ACB', 'CP']).all():
        raise ValueError('Expected unique CP/ACB neurons')
    neurons = neurons.sort_values(['region', 'unit_id']).reset_index(drop=True)
    values, support, signature = extract(cfg, neurons, Path(cfg.get('embedding_cache', str(cache))))
    if cfg.get('reuse_distributions'):
        source = Path(cfg.reuse_distributions)
        previous_cfg = OmegaConf.load(source / 'config.yaml')
        if OmegaConf.to_container(previous_cfg.extraction) != signature:
            raise ValueError('Representative-state source uses different windows or embeddings')
        for key in ['representatives', 'seed', 'clustering_iterations', 'clustering_batch_size']:
            if previous_cfg[key] != cfg[key]:
                raise ValueError(f'Representative-state source differs in {key}')
        with np.load(source / 'cache/compressed_distributions.npz') as previous:
            np.testing.assert_array_equal(previous['unit_id'], neurons.unit_id)
            centers, weights, errors = (previous[key] for key in ['centers', 'weights', 'mean_cosine_quantization_error'])
        print('Reusing identical representative states and weights from the reference analysis.', flush=True)
    else:
        centers, weights, errors = quantize(values, cfg.representatives, cfg)
    np.savez_compressed(cache / 'compressed_distributions.npz', centers=centers, weights=weights,
                        unit_id=neurons.unit_id.to_numpy(), mean_cosine_quantization_error=errors)
    matrix, residual = pairwise_transport(centers, weights, cfg, cache)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    assert np.isfinite(matrix).all() and (matrix >= 0).all() and (matrix <= 2).all()
    # Compare higher-resolution distributions on pairs from all three blocks.
    rng = np.random.default_rng(cfg.seed)
    acb = np.flatnonzero(neurons.region.eq('ACB'))
    cp = np.flatnonzero(neurons.region.eq('CP'))
    candidates = {'ACB–ACB': [(i,j) for p,i in enumerate(acb) for j in acb[p+1:]],
                  'CP–CP': [(i,j) for p,i in enumerate(cp) for j in cp[p+1:]],
                  'ACB–CP': [(i,j) for i in acb for j in cp]}
    selected = [(group, *pairs[k]) for group,pairs in candidates.items()
                for k in rng.choice(len(pairs), min(cfg.validation_pairs_per_group,len(pairs)), replace=False)]
    selected_units = sorted({i for _, i, j in selected} | {j for _, i, j in selected})
    refined, refined_weights, refined_errors = quantize(values[selected_units], cfg.validation_representatives, cfg)
    lookup = {unit: index for index,unit in enumerate(selected_units)}
    validations = []
    for group, i, j in selected:
        a,b = lookup[i],lookup[j]
        distance, _ = transport_distance(refined[a], refined_weights[a], refined[b], refined_weights[b], cfg.get('metric', 'cosine'))
        validations.append(dict(group=group, unit_a=neurons.unit_id.iloc[i], unit_b=neurons.unit_id.iloc[j],
                                distance=matrix[i,j], higher_resolution_distance=distance,
                                absolute_change=abs(distance-matrix[i,j])))
    validation = pd.DataFrame(validations)
    validation.to_csv(output / 'resolution_validation.csv', index=False)
    pd.DataFrame(matrix, index=neurons.unit_id, columns=neurons.unit_id).rename_axis('unit_id').to_csv(output / 'neuron_transport_distance.csv')
    support['mean_cosine_quantization_error'] = errors
    support.to_csv(output / 'neuron_order.csv', index=False)
    summaries = []
    for group, pairs in candidates.items():
        costs = np.array([matrix[i,j] for i,j in pairs])
        summaries.append(dict(group=group, pairs=len(costs), mean_distance=costs.mean(), median_distance=np.median(costs)))
    pd.DataFrame(summaries).to_csv(output / 'region_distance_summary.csv', index=False)
    run_config = OmegaConf.to_container(cfg)
    run_config.update(extraction=signature, transport_mass_residual_tolerance=1e-7,
                      validation_spearman=float(spearmanr(validation.distance, validation.higher_resolution_distance).statistic),
                      validation_median_absolute_change=float(validation.absolute_change.median()),
                      validation_maximum_absolute_change=float(validation.absolute_change.max()))
    OmegaConf.save(OmegaConf.create(run_config), output / 'config.yaml')
    plot_matrix(matrix, neurons, signature, cfg, output)
    if cfg.get('comparison'):
        plot_comparison(matrix, neurons, signature, cfg, output)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print(f'Validation: Spearman={run_config["validation_spearman"]:.4f}; median/max absolute change='
          f'{validation.absolute_change.median():.6f}/{validation.absolute_change.max():.6f}; mass error={residual:.2e}', flush=True)
    print(f'Saved {output / "neuron_transport_distance.png"}', flush=True)
