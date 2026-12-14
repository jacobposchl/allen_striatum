"""Temporal spike-count correlations of same-recording nuCLR neighbors."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import pearsonr

from src.data.io import require_compute
from src.data.recording import Recording


def neighbor_scores(correlations, nearest, rate_bin, neighbor_counts):
    """Exact expected means for uniform and rate-stratified sampling without replacement."""
    results = []
    for anchor in range(len(correlations)):
        peers = np.flatnonzero(np.arange(len(correlations)) != anchor)
        pool = correlations[anchor, peers]
        expected = pool.mean()
        population_variance = pool.var()
        for k in neighbor_counts:
            chosen = nearest[anchor, :k]
            observed = correlations[anchor, chosen].mean()
            random_variance = population_variance/k*(len(peers)-k)/(len(peers)-1)
            matched_sum, matched_variance = 0., 0.
            for value in np.unique(rate_bin):
                count = int((rate_bin[chosen] == value).sum())
                if count == 0:
                    continue
                eligible = peers[rate_bin[peers] == value]
                candidate_values = correlations[anchor, eligible]
                if count > len(eligible):
                    raise ValueError('Rate-matched sample exceeds its candidate pool')
                matched_sum += count*candidate_values.mean()
                if len(eligible) > 1:
                    matched_variance += count*(len(eligible)-count)/(len(eligible)-1)*candidate_values.var()
            matched_expected = matched_sum/k
            matched_sd = np.sqrt(matched_variance)/k
            random_sd = np.sqrt(random_variance)
            results.append(dict(local_row=anchor, k=k, neighbor_mean_r=observed,
                                expected_random_r=expected, excess_random_r=observed-expected,
                                random_set_sd=random_sd,
                                random_set_z=(observed-expected)/random_sd if random_sd > 1e-12 else np.nan,
                                expected_rate_matched_r=matched_expected, excess_rate_matched_r=observed-matched_expected,
                                rate_matched_set_sd=matched_sd,
                                rate_matched_set_z=(observed-matched_expected)/matched_sd if matched_sd > 1e-12 else np.nan))
    return pd.DataFrame(results)


def run(cfg):
    require_compute()
    folder, output = Path(cfg.analysis_folder), Path(cfg.output)
    dt = float(cfg.bin_size_s)
    neighbor_counts = [int(k) for k in cfg.neighbors]
    if not np.isfinite(dt) or dt <= 0 or not neighbor_counts or min(neighbor_counts) < 1:
        raise ValueError('Positive bin size and neighbor counts are required')
    frame = pd.read_csv(folder/'umap_6d/neuron_coordinates.csv', dtype={'animal': str})
    metadata = pd.read_csv(folder/'unit_metadata.csv', dtype={'animal': str})
    keys = ['recording_id', 'source_unit_row']
    source_index = pd.MultiIndex.from_frame(metadata[keys])
    target_index = pd.MultiIndex.from_frame(frame[keys])
    if not source_index.is_unique or not target_index.is_unique:
        raise ValueError('Neuron identities must be unique')
    rows = source_index.get_indexer(target_index)
    if (rows < 0).any():
        raise ValueError('Missing original embedding')
    with np.load(folder/'neuron_embeddings.npz') as arrays:
        embeddings = arrays['trained'][rows].astype(np.float64)
    if not np.isfinite(embeddings).all() or not (np.linalg.norm(embeddings, axis=1) > 0).all():
        raise ValueError('Embeddings must be finite and nonzero')
    if frame.groupby('recording_id').size().min() <= max(neighbor_counts):
        raise ValueError('Each recording needs more neurons than the largest K')
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output/'config.yaml', resolve=True)
    results, summaries, neighbors = [], [], []
    for recording_id, group in frame.groupby('recording_id', sort=False):
        with Recording(Path(cfg.recording_root)/(recording_id+'.h5')) as recording:
            intervals = recording.intervals(str(cfg.domain), buffer_s=float(cfg.buffer_s))
            edge_sets = [start+np.arange(int(np.floor((stop-start)/dt))+1)*dt for start, stop in intervals
                         if stop-start >= dt]
            if not edge_sets or sum(len(edges)-1 for edges in edge_sets) < 3:
                raise ValueError(f'Insufficient temporal coverage: {recording_id}')
            counts = []
            for row in group.itertuples():
                stored = recording.units.iloc[int(row.source_unit_row)]
                if str(stored.id) != str(row.id):
                    raise ValueError('Stored neuron identity differs from saved embedding metadata')
                spikes = recording.spikes(int(row.source_unit_row))
                if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
                    raise ValueError('Invalid spike timestamps')
                values = np.concatenate([np.diff(np.searchsorted(spikes, edges, side='left')) for edges in edge_sets])
                expected_spikes = sum(np.searchsorted(spikes, edges[-1], side='left')-
                                      np.searchsorted(spikes, edges[0], side='left') for edges in edge_sets)
                if values.sum() != expected_spikes:
                    raise ValueError('Binning did not preserve spike counts')
                counts.append(values)
        counts = np.asarray(counts, dtype=np.float64)
        if not (counts.std(axis=1) > 0).all():
            raise ValueError(f'Constant spike-count time series in {recording_id}')
        rates = counts.mean(axis=1)/dt
        correlations = np.corrcoef(counts)
        np.testing.assert_allclose(correlations, correlations.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(correlations), 1, atol=1e-12)
        vectors = embeddings[group.index]
        vectors = vectors/np.linalg.norm(vectors, axis=1, keepdims=True)
        distances = np.clip(1-vectors@vectors.T, 0, 2)
        np.fill_diagonal(distances, np.inf)
        nearest = np.argsort(distances, axis=1, kind='stable')[:, :max(neighbor_counts)]
        if (nearest == np.arange(len(group))[:, None]).any():
            raise ValueError('Self included among nearest neighbors')
        np.testing.assert_allclose(correlations[0, nearest[0, 0]],
                                   pearsonr(counts[0], counts[nearest[0, 0]]).statistic, atol=1e-12)
        rate_bin = np.asarray(pd.qcut(rates, int(cfg.rate_bins), labels=False, duplicates='drop'), dtype=int)
        metrics = neighbor_scores(correlations, nearest, rate_bin, neighbor_counts)
        local = group.reset_index(drop=True).copy()
        local['local_row'] = np.arange(len(local))
        local['behavior_rate_hz'] = rates
        local['rate_bin'] = rate_bin
        result = metrics.merge(local, on='local_row', validate='many_to_one').drop(columns='local_row')
        results.append(result)
        for anchor, selected in enumerate(nearest):
            for rank, other in enumerate(selected, 1):
                neighbors.append(dict(recording_id=recording_id, anchor_source_unit_row=int(local.iloc[anchor].source_unit_row),
                                      neighbor_source_unit_row=int(local.iloc[other].source_unit_row), rank=rank,
                                      cosine_distance=distances[anchor, other], correlation_r=correlations[anchor, other]))
        summaries.append(dict(recording_id=recording_id, neurons=len(group), time_bins=counts.shape[1],
                              bin_size_s=dt, analyzed_duration_s=counts.shape[1]*dt, intervals=len(edge_sets),
                              mean_pair_correlation=float(correlations[np.triu_indices(len(group), 1)].mean())))
        print(f'{recording_id}: {len(group)} neurons × {counts.shape[1]} time bins; '
              f'mean pair r={summaries[-1]["mean_pair_correlation"]:.4f}', flush=True)
    metrics = pd.concat(results, ignore_index=True)
    if len(metrics) != len(frame)*len(neighbor_counts) or metrics.duplicated(keys+['k']).any():
        raise ValueError('Expected one score per neuron and K')
    required = ['neighbor_mean_r', 'expected_random_r', 'excess_random_r',
                'expected_rate_matched_r', 'excess_rate_matched_r']
    if not np.isfinite(metrics[required]).all().all():
        raise ValueError('Nonfinite temporal correlation scores')
    metrics.to_csv(output/'neuron_neighbor_correlations.csv', index=False)
    pd.DataFrame(neighbors).to_csv(output/'nearest_neighbor_pairs.csv', index=False)
    pd.DataFrame(summaries).to_csv(output/'recording_coverage.csv', index=False)
    summary = metrics.groupby('k')[required].mean()
    session_summary = metrics.groupby(['recording_id', 'k'])[required].mean().reset_index()
    summary.to_csv(output/'summary_by_k.csv')
    session_summary.to_csv(output/'summary_by_recording_k.csv', index=False)
    plot(metrics, cfg, output)
    print(summary.to_string(), flush=True)
    print(f'Completed: {output}', flush=True)


def plot(metrics, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    # A shared robust color range keeps a few large effects from hiding most neurons.
    limit = max(float(np.quantile(metrics[['excess_random_r', 'excess_rate_matched_r']].abs().to_numpy(), .98)), 1e-8)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    for field, name, title, expectation in [
        ('excess_random_r', 'random', 'Random same-recording peers', 'Expected r: average correlation with all other selected neurons in the same recording.'),
        ('excess_rate_matched_r', 'rate_matched', 'Firing-rate-matched same-recording peers',
         f'Expected r: random same-recording neighbors matching the KNN set’s counts in {cfg.rate_bins} recording-specific firing-rate quantile bins.')]:
        fig, axes = plt.subplots(len(cfg.neighbors), 3, figsize=(17, 16), squeeze=False)
        for row, k in enumerate(cfg.neighbors):
            selected = metrics[metrics.k.eq(k)].sample(frac=1, random_state=int(cfg.seed))
            for column, (x, y) in enumerate([(1, 2), (3, 4), (5, 6)]):
                ax = axes[row, column]
                ax.scatter(selected[f'umap_{x}'], selected[f'umap_{y}'], c=selected[field], cmap='RdBu_r',
                           norm=norm, s=13, alpha=.9, linewidths=0)
                ax.set(title=f'K = {k} · mean Δr = {selected[field].mean():+.3f}', xlabel=f'UMAP {x}',
                       ylabel=f'UMAP {y}', xticks=[], yticks=[])
                ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle('nuCLR neighbors · temporal correlation above expectation', fontsize=20, weight='bold', y=.98)
        fig.text(.46, .952, title, ha='center', fontsize=14)
        fig.text(.46, .925, f'1,012 neurons · {cfg.bin_size_s:g} s spike-count bins · unchanged 6D UMAP · red: above expectation; blue: below',
                 ha='center', fontsize=11)
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r'), cax=fig.add_axes([.91, .29, .017, .42]), extend='both')
        bar.set_label('Mean neighbor Pearson r − expected r')
        fig.text(.055, .025,
                 'KNN: cosine distance in original 128D nuCLR means, restricted to simultaneously recorded CP/ACB neurons; self excluded.\n'
                 f'{expectation}\n'
                 'Correlation is the mean of individual pairwise Pearson correlations across complete behavior bins, including silence; no smoothing or gap filling.\n'
                 'Includes shared behavioral modulation and slow changes; descriptive training-cohort analysis, not a connectivity or significance test.\n'
                 f'Shared color limits ±{limit:.3f} Δr (98th percentile of absolute effects across both baselines/K); larger effects saturate. Full values retained in CSV.',
                 fontsize=9, color='#526171')
        fig.subplots_adjust(left=.055, right=.865, top=.89, bottom=.11, hspace=.36, wspace=.22)
        fig.savefig(output/f'nuclr_neighbor_correlation_{name}.png', dpi=160, facecolor='white')
        plt.close(fig)
