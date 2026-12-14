"""Purged time-split readout of original NuCLR window embeddings from population states."""
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch

from src.common.analysis import sha256
from src.common.checkpoints import load_model
from src.data.recording import Recording


def extract(cfg, output):
    source = Path(cfg.source)
    dynamic_cfg = OmegaConf.load(source / 'config.yaml')
    identity_source = Path(dynamic_cfg.identity_source)
    identity_cfg = OmegaConf.load(identity_source / 'config.yaml')
    extraction = OmegaConf.load(identity_source / 'cache' / cfg.recording_id / 'extraction.yaml')
    checkpoint = Path(identity_cfg.checkpoint)
    if sha256(checkpoint) != extraction.checkpoint_sha256:
        raise ValueError('Original encoder does not match the frozen identities')
    frame = pd.read_csv(source / 'dynamic_windows.csv').rename_axis('source_row').reset_index()
    frame = frame.loc[frame.recording_id.eq(cfg.recording_id)].copy()
    partitions = pd.read_csv(source / 'recordings' / cfg.recording_id / 'partitions.csv')
    duration = float(identity_cfg.window_duration_s)
    frame['embedding_start_source_s'] = frame.forecast_start_source_s - duration
    frame['block'] = -1
    for part in partitions.itertuples():
        contained = (frame.partition.eq(part.partition)
                     & (frame.embedding_start_source_s >= part.start_source_s - 1e-7)
                     & (frame.forecast_start_source_s <= part.stop_source_s + 1e-7))
        frame.loc[contained, 'block'] = part.block
    frame = frame.loc[frame.block.ge(0)].reset_index(drop=True)
    units = pd.read_csv(identity_source / 'cache' / cfg.recording_id / 'units.csv')
    rows = np.asarray(extraction.source_unit_rows, dtype=int)
    # Attention must see the original complete population, including silent units.
    if not np.array_equal(units.source_unit_row.to_numpy(), rows):
        raise ValueError('Original extraction population order changed')
    match = np.flatnonzero(units.unit_id.to_numpy() == cfg.unit_id)
    if len(match) != 1:
        raise ValueError('Expected exactly one matching neuron')
    target = int(match[0])
    states = np.load(source / 'cache/dynamic_states.npz')['states'][frame.source_row]
    signature = dict(checkpoint_sha256=str(extraction.checkpoint_sha256),
                     dynamic_states_sha256=sha256(source / 'cache/dynamic_states.npz'),
                     dynamic_windows_sha256=sha256(source / 'dynamic_windows.csv'),
                     source_identity=str(extraction.source_identity),
                     unit_id=int(cfg.unit_id), recording_id=str(cfg.recording_id))
    cache = output / 'cache/window_embeddings.npz'
    if cache.exists():
        metadata = OmegaConf.to_container(OmegaConf.load(cache.with_suffix('.yaml')))
        saved = np.load(cache)
        if metadata != signature or not np.array_equal(saved['source_row'], frame.source_row):
            raise ValueError('Cached embeddings do not match requested inputs')
        print(f'Reusing {len(frame):,} aligned embeddings', flush=True)
        return frame, states, saved['embeddings'], saved['rates'], units.iloc[target], duration
    model, training_cfg, _ = load_model(checkpoint, cfg.device)
    model.attention_chunk_size = int(cfg.attention_chunk_size)
    bin_size = float(training_cfg['sampling']['bin_size'])
    if not np.isclose(model.time_bins * bin_size, duration):
        raise ValueError('Original NuCLR window duration changed')
    embeddings, rates = [], []
    ends = frame.forecast_start_source_s.to_numpy()
    started = time.monotonic()
    with Recording(Path(dynamic_cfg.recording_root) / f'{cfg.recording_id}.h5') as recording:
        if recording.identity != extraction.source_identity:
            raise ValueError('Recording changed since original identity extraction')
        spikes = [recording.spikes(int(row), ends.min() - duration, ends.max()) for row in rows]
        with torch.inference_mode():
            for i, end in enumerate(ends):
                edges = end - duration + np.arange(model.time_bins + 1) * bin_size
                counts = np.stack([np.diff(np.searchsorted(s, edges, side='left')) for s in spikes])
                value = model(torch.as_tensor(counts[None], dtype=torch.float32, device=cfg.device))
                embeddings.append(value.embedding[0, target].cpu().numpy())
                rates.append([counts[target].sum() / duration, counts.sum() / (len(rows) * duration),
                              frame.population_rate_hz.iloc[i]])
                if (i + 1) % 100 == 0 or i == 0 or i + 1 == len(ends):
                    print(f'Encoded {i + 1:,}/{len(ends):,} windows ({time.monotonic() - started:.0f}s)', flush=True)
    embeddings, rates = np.asarray(embeddings), np.asarray(rates)
    if not np.isfinite(embeddings).all() or np.std(embeddings, axis=0).max() == 0:
        raise ValueError('Invalid or constant target embeddings')
    np.savez_compressed(cache, embeddings=embeddings, rates=rates, source_row=frame.source_row.to_numpy())
    OmegaConf.save(OmegaConf.create(signature), cache.with_suffix('.yaml'))
    del model
    torch.cuda.empty_cache()
    return frame, states, embeddings, rates, units.iloc[target], duration


def spaced_queries(frame, partition, spacing):
    """Evaluate nonoverlapping target windows in each original temporal block."""
    indices = []
    for _, group in frame.loc[frame.partition.eq(partition)].groupby('block'):
        previous = -np.inf
        for row in group.sort_values('forecast_start_source_s').itertuples():
            if row.forecast_start_source_s - previous >= spacing - 1e-7:
                indices.append(row.Index)
                previous = row.forecast_start_source_s
    return np.asarray(indices, dtype=int)


def neighbor_order(features, times, reference, queries, gap, max_neighbors):
    distances = cdist(features[queries], features[reference])
    eligible = np.abs(times[queries, None] - times[reference][None]) >= gap
    if (eligible.sum(axis=1) < max_neighbors).any():
        raise ValueError('Too few temporally separated reference windows')
    distances[~eligible] = np.inf
    return reference[np.argsort(distances, axis=1)[:, :max_neighbors]], eligible


def evaluate(cfg, frame, states, embeddings, rates):
    reference = np.flatnonzero(frame.partition.eq('train'))
    probe = spaced_queries(frame, 'probe', cfg.evaluation_spacing_s)
    test = spaced_queries(frame, 'test', cfg.evaluation_spacing_s)
    times = frame.forecast_start_source_s.to_numpy()
    rate_features = StandardScaler().fit(rates[reference]).transform(rates)
    features = {'Dynamic state kNN': states, 'Firing-rate kNN': rate_features,
                'Recording-time kNN': times[:, None]}
    mean = embeddings[reference].mean(axis=0)
    predictions = {'Static mean': np.broadcast_to(mean, embeddings[test].shape)}
    tuning, selected = [], {'Static mean': 0}
    test_neighbors = {}
    for name, values in features.items():
        order, _ = neighbor_order(values, times, reference, probe, cfg.exclude_time_s, max(cfg.neighbor_counts))
        losses = []
        for k in cfg.neighbor_counts:
            loss = np.mean((embeddings[order[:, :k]].mean(axis=1) - embeddings[probe]) ** 2)
            losses.append(loss)
            tuning.append(dict(method=name, size=k, probe_mse=loss))
        k = int(cfg.neighbor_counts[int(np.argmin(losses))])
        order, eligible = neighbor_order(values, times, reference, test, cfg.exclude_time_s, max(cfg.neighbor_counts))
        predictions[name] = embeddings[order[:, :k]].mean(axis=1)
        test_neighbors[name] = order[:, :k]
        selected[name] = k
    # A compact, explicit state-conditioned summary: state centers + mean neuron vectors.
    prototypes = []
    for count in cfg.prototype_counts:
        clustering = KMeans(n_clusters=int(count), n_init=10, random_state=cfg.seed).fit(states[reference])
        responses = np.stack([embeddings[reference][clustering.labels_ == j].mean(axis=0) for j in range(count)])
        loss = np.mean((responses[clustering.predict(states[probe])] - embeddings[probe]) ** 2)
        tuning.append(dict(method='State prototypes', size=count, probe_mse=loss))
        prototypes.append((loss, clustering, responses))
    _, clustering, responses = min(prototypes, key=lambda item: item[0])
    predictions['State prototypes'] = responses[clustering.predict(states[test])]
    selected['State prototypes'] = len(responses)
    target = embeddings[test]
    baseline_error = ((target - mean) ** 2).mean(axis=1)
    rng = np.random.default_rng(cfg.seed)
    blocks = frame.iloc[test].block.to_numpy()
    unique = np.unique(blocks)
    draws = rng.integers(0, len(unique), size=(cfg.bootstrap_repeats, len(unique)))
    base_sums = np.array([baseline_error[blocks == block].sum() for block in unique])
    metrics, errors = [], {}
    for name, prediction in predictions.items():
        error = ((target - prediction) ** 2).mean(axis=1)
        sums = np.array([error[blocks == block].sum() for block in unique])
        distribution = 1 - sums[draws].sum(axis=1) / base_sums[draws].sum(axis=1)
        low, high = np.quantile(distribution, [.025, .975])
        metrics.append(dict(method=name, size=selected[name], test_mse=error.mean(),
                            variance_explained_vs_train_mean=1 - error.sum() / baseline_error.sum(),
                            bootstrap_low=low, bootstrap_high=high, test_windows=len(test)))
        errors[name] = error
    # Neighbors are assessed in the full 128D target space, with eligible random pairs as baseline.
    target_distances = cdist(target, embeddings[reference])
    chance = np.sum(target_distances * eligible, axis=1) / eligible.sum(axis=1)
    pair_rows = []
    for name, neighbors in test_neighbors.items():
        distance = np.linalg.norm(target[:, None] - embeddings[neighbors], axis=-1).mean(axis=1)
        for i, query in enumerate(test):
            pair_rows.append(dict(source_row=int(frame.source_row.iloc[query]), block=int(blocks[i]),
                                  method=name, neighbor_distance=distance[i], random_distance=chance[i],
                                  distance_ratio=distance[i] / chance[i]))
    return (pd.DataFrame(metrics), pd.DataFrame(tuning), pd.DataFrame(pair_rows), reference, probe,
            test, predictions, test_neighbors, clustering, responses, mean)


def plot_results(cfg, output, frame, states, embeddings, result):
    metrics, _, pairs, reference, probe, test, predictions, neighbors, clustering, responses, mean = result
    coordinates = pd.read_csv(Path(cfg.source) / 'dynamic_umap/coordinates.csv').set_index('source_row')
    xy = coordinates.loc[frame.source_row, ['session_umap_1', 'session_umap_2']].to_numpy()
    pca = PCA(n_components=2).fit(embeddings[reference])
    neuron_xy = pca.transform(embeddings)
    minutes = (frame.forecast_start_source_s.to_numpy() - frame.embedding_start_source_s.min()) / 60
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    ax = axes[0, 0]
    points = ax.scatter(*xy.T, c=neuron_xy[:, 0], s=6, cmap='coolwarm', rasterized=True)
    ax.set(title='Population-state UMAP\nColor: neuron embedding PC1', xlabel='UMAP 1', ylabel='UMAP 2')
    fig.colorbar(points, ax=ax, label='Neuron embedding PC1')
    ax = axes[0, 1]
    points = ax.scatter(*neuron_xy.T, c=minutes, s=6, cmap='viridis', rasterized=True)
    ax.set(title='One neuron’s time-varying NuCLR embeddings',
           xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} of training variance)',
           ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    fig.colorbar(points, ax=ax, label='Recording time (min from analyzed start)')
    ax = axes[1, 0]
    names = list(pairs.method.unique())
    ax.boxplot([pairs.loc[pairs.method.eq(name), 'distance_ratio'] for name in names],
               tick_labels=['Dynamic state', 'Firing rates', 'Recording time'], showfliers=False)
    ax.axhline(1, color='black', linestyle='--', linewidth=1)
    ax.set(title='Do nearby states have nearby neuron embeddings?',
           ylabel='128D neighbor distance / eligible random distance\nLower means more similar neuron embeddings')
    ax = axes[1, 1]
    values = metrics.variance_explained_vs_train_mean.to_numpy()
    x = np.arange(len(metrics))
    ax.bar(x, values, color=['#aaaaaa', '#2878b5', '#dd8b2b', '#55a868', '#8064a2'])
    ax.errorbar(x, values, yerr=np.maximum(0, np.array([values - metrics.bootstrap_low,
                                                     metrics.bootstrap_high - values])), fmt='none', color='black', capsize=4)
    ax.axhline(0, color='black', linewidth=1)
    ax.set(xticks=x, xticklabels=['Static\nmean', 'Dynamic\nkNN', 'Rate\nkNN', 'Time\nkNN', f'{len(responses)} state\nprototypes'],
           ylabel='Held-out variance explained vs training mean', title='Can we summarize the changing neuron embedding?')
    for i, value in enumerate(values):
        ax.annotate(f'{value:.1%}', (i, value), xytext=(0, 8 if value >= 0 else -17), textcoords='offset points', ha='center', fontsize=9)
    fig.suptitle(f'December 10 · unit {cfg.unit_id} · dynamic states → neuron embedding variation', fontsize=16)
    fig.text(.5, .015, f'Original 10 s NuCLR embeddings aligned to 1 s dynamic-state endpoints. All retained times, not trial-only.\n'
             f'{len(test)} nonoverlapping test windows; neighbors ≥{cfg.exclude_time_s:g} s away. Sizes chosen on probe windows; '
             'error bars resample 10 time blocks.\nEncoders already trained; this tests a downstream readout, not generalization of NuCLR to unseen data.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .95))
    fig.savefig(output / 'overview.png', dpi=cfg.dpi)
    plt.close(fig)
    # A prespecified typical query, selected by median neuron-PC1 rather than a best-performing example.
    query_position = np.argsort(neuron_xy[test, 0])[len(test) // 2]
    query = test[query_position]
    close = neighbors['Dynamic state kNN'][query_position]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, coords, title in zip(axes, [xy, neuron_xy], ['Population-state UMAP', 'Neuron embedding PCA']):
        ax.scatter(*coords.T, s=6, color='#d2d2d2', alpha=.65)
        ax.scatter(*coords[close].T, s=38, c='#2878b5', label=f'{len(close)} nearest training states')
        ax.scatter(*coords[query], s=160, c='#c83e42', marker='*', edgecolors='black', label='Held-out query', zorder=5)
        ax.set(title=title, xlabel='Dimension 1', ylabel='Dimension 2')
        ax.legend(fontsize=9)
    fig.suptitle(f'Same query and state-neighbor windows in both spaces · unit {cfg.unit_id}')
    fig.text(.5, .02, 'Query chosen at median test PC1. Neighbors selected in original 32D state space, not UMAP.\n'
             'Neighbor similarity and prediction scores above use all 128 neuron-embedding dimensions.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .94))
    fig.savefig(output / 'neighbor_example.png', dpi=cfg.dpi)
    plt.close(fig)
    frame = frame.copy()
    frame['neuron_pc1'], frame['neuron_pc2'] = neuron_xy.T
    frame['state_prototype'] = clustering.predict(states)
    frame['readout_role'] = 'unused'
    frame.loc[reference, 'readout_role'] = 'reference'
    frame.loc[probe, 'readout_role'] = 'probe'
    frame.loc[test, 'readout_role'] = 'test'
    frame.to_csv(output / 'windows.csv', index=False)
    np.savez_compressed(output / 'state_summary.npz', dynamic_centers=clustering.cluster_centers_,
                        neuron_mean_embeddings=responses, neuron_residual_embeddings=responses - mean,
                        static_reference_mean=mean, reference_occupancy=np.bincount(clustering.labels_),
                        test_source_rows=frame.source_row.to_numpy()[test], test_embeddings=embeddings[test],
                        test_dynamic_knn_predictions=predictions['Dynamic state kNN'],
                        test_prototype_predictions=predictions['State prototypes'])


def run(cfg):
    if cfg.exclude_time_s < 10 or cfg.evaluation_spacing_s < 10 or min(cfg.neighbor_counts) < 1:
        raise ValueError('Require nonoverlapping 10 s query windows and separated neighbors')
    torch.set_num_threads(int(cfg.cpu_threads))
    output = Path(cfg.output)
    (output / 'cache').mkdir(parents=True, exist_ok=True)
    frame, states, embeddings, rates, unit, duration = extract(cfg, output)
    result = evaluate(cfg, frame, states, embeddings, rates)
    metrics, tuning, pairs, reference, probe, test, *_ = result
    metrics.to_csv(output / 'metrics.csv', index=False)
    tuning.to_csv(output / 'probe_tuning.csv', index=False)
    pairs.to_csv(output / 'neighbor_distances.csv', index=False)
    for i, name in enumerate(['neuron_10s_rate_hz', 'population_10s_rate_hz', 'population_1s_rate_hz']):
        frame[name] = rates[:, i]
    cfg.region, cfg.cell_label = str(unit.region), str(unit.label)
    cfg.window_duration_s = duration
    cfg.reference_windows, cfg.probe_windows, cfg.test_windows = len(reference), len(probe), len(test)
    cfg.silent_target_windows = int(np.sum(rates[:, 0] == 0))
    cfg.method = ('Euclidean raw 32D endpoint-state neighbors; original 128D pre-projector neuron targets; '
                  'reference=train, tuning=probe, evaluation=test; 10 s windows contained within each partition; '
                  'rate control uses neuron 10 s rate and population 10 s/1 s rates, standardized on reference; '
                  'KMeans prototypes learned on reference states with mean reference neuron responses; '
                  'bootstrap uncertainty conditional on fitted encoders and readout')
    OmegaConf.save(cfg, output / 'config.yaml')
    plot_results(cfg, output, frame, states, embeddings, result)
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Neuron state summary</title>'
        '<body style="font:16px/1.6 system-ui;max-width:1400px;margin:30px auto">'
        f'<h1>December 10 · unit {cfg.unit_id} ({unit.region}, {unit.label})</h1>'
        '<p>One original NuCLR neuron embedding per 10-second window, aligned to the dynamic population state '
        'from its final second. All retained recording times are included. The original full population is '
        'supplied to NuCLR attention; these are population-contextualized neuron representations.</p>'
        f'<p>{len(reference)} training reference windows, {len(probe)} probe windows for choosing neighborhood size, '
        f'and {len(test)} nonoverlapping test windows across 10 time blocks. Neighbors must be at least '
        f'{cfg.exclude_time_s:g} seconds apart. Both models already exist; static pretraining included all times. '
        'This is a downstream, within-recording readout assessment.</p>'
        '<img width="100%" src="overview.png"><img width="100%" src="neighbor_example.png">'
        '<p>The state summary stores one 128D neuron response vector per state prototype, plus the static reference '
        'mean. Its predictive value is quantified separately from the full kNN reference library. Rates and '
        'recording time are competing readouts. Explained variance uses the training-mean embedding as baseline, '
        'and can be negative. Bootstrap intervals resample test blocks, conditional on fitted models.</p>'
        + metrics.to_html(index=False, float_format=lambda x: f'{x:.4f}')
        + '<p><a href="state_summary.npz">State-conditioned summary arrays</a> · '
        '<a href="windows.csv">Window metadata</a> · <a href="metrics.csv">Metrics</a> · '
        '<a href="probe_tuning.csv">Probe selection</a> · <a href="config.yaml">Analysis settings</a></p></body>')
    print(metrics.to_string(index=False), flush=True)
    print(f'Saved analysis to {output}', flush=True)
