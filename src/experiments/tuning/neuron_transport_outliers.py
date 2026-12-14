"""Diagnose high-distance neurons using activity, QC and an active-window control."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed, parallel_config
from omegaconf import OmegaConf
from scipy.stats import spearmanr, wasserstein_distance

from src.experiments.tuning.neuron_transport import quantize, solve_pair, transport_distance


def run(source):
    source = Path(source)
    cfg = OmegaConf.load(source / 'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    output = source / 'outlier_diagnostics'
    output.mkdir(parents=True, exist_ok=True)
    task = Path(cfg.task_source)
    units = pd.read_csv(task / 'units.csv')
    neurons = pd.read_csv(source / 'neuron_order.csv')
    unit_rows = pd.Series(np.arange(len(units)), index=units.id).loc[neurons.unit_id].to_numpy()
    matrix_table = pd.read_csv(source / 'neuron_transport_distance.csv', index_col=0)
    np.testing.assert_array_equal(matrix_table.index.astype(str), neurons.unit_id.astype(str))
    np.testing.assert_array_equal(matrix_table.columns.astype(str), neurons.unit_id.astype(str))
    matrix = matrix_table.to_numpy()
    diagonal_free = matrix.copy()
    np.fill_diagonal(diagonal_free, np.nan)
    for name, quantile in [('median_ot', .5), ('q10_ot', .1)]:
        neurons[name] = np.nanquantile(diagonal_free, quantile, axis=1)
    neurons['mean_ot'] = np.nanmean(diagonal_free, axis=1)
    neurons['high_ot'] = neurons.median_ot >= neurons.median_ot.quantile(.95)
    with np.load(task / 'cache/behavior_controls.npz') as data:
        counts = data['rates'].reshape(-1, len(units))[:, unit_rows].T.astype(np.float64)
    np.testing.assert_array_equal((counts > 0).sum(1), neurons.active_windows)
    neurons['task_rate_hz'] = counts.mean(1)
    neurons['active_window_rate_hz'] = counts.sum(1) / (counts > 0).sum(1)
    neurons = neurons.merge(units, left_on='unit_id', right_on='id', suffixes=('', '_source'), validate='one_to_one')
    np.testing.assert_array_equal(neurons.region, neurons.ccf_acronym)
    high = np.flatnonzero(neurons.high_ot)
    full_source = Path(OmegaConf.load(Path(cfg.comparison) / 'config.yaml').comparison)
    full = pd.read_csv(full_source / 'neuron_transport_distance.csv', index_col=0)
    np.testing.assert_array_equal(full.index.astype(str), neurons.unit_id.astype(str))
    full_matrix = full.to_numpy()
    np.fill_diagonal(full_matrix, np.nan)
    neurons['full_recording_median_cosine_ot'] = np.nanmedian(full_matrix, axis=1)
    correlations = []
    for group, frame in [('All neurons', neurons), *[(f'{r} {t}', g) for (r, t), g in neurons.groupby(['region', 'predicted_cell_type'])]]:
        correlations.append(dict(group=group, n=len(frame), comparison='task firing rate vs median OT',
                                 spearman=spearmanr(frame.task_rate_hz, frame.median_ot).statistic))
    upper = np.triu_indices(len(neurons), 1)
    # Count-only transport is a descriptive control, not a fit to the embedding matrix.
    for name, values in [('spike count', counts), ('log1p spike count', np.log1p(counts))]:
        sorted_counts = np.sort(values, axis=1)
        costs = np.empty(len(upper[0]))
        for start in range(0, len(costs), 1000):
            block = slice(start, start+1000)
            costs[block] = abs(sorted_counts[upper[0][block]] - sorted_counts[upper[1][block]]).mean(1)
        for k in np.linspace(0, len(costs)-1, 12, dtype=int):
            i, j = upper[0][k], upper[1][k]
            np.testing.assert_allclose(costs[k], wasserstein_distance(values[i], values[j]), atol=1e-12)
        correlations.append(dict(group='All pairs (dependent observations)', n=len(costs),
                                 comparison=f'{name} Wasserstein vs embedding OT',
                                 spearman=spearmanr(costs, matrix[upper]).statistic))

    with np.load(source / 'cache/compressed_distributions.npz') as compressed:
        centers, original_weights = compressed['centers'], compressed['weights']
    values = np.load(Path(cfg.embedding_cache) / 'task_window_embeddings.npy', mmap_mode='r')
    active_weights = np.zeros_like(original_weights)
    for i in range(len(neurons)):
        labels = (values[i] @ centers[i].T).argmax(axis=1)
        active = counts[i] > 0
        active_weights[i] = np.bincount(labels[active], minlength=centers.shape[1]) / active.sum()
    np.testing.assert_allclose(active_weights.sum(1), 1, atol=1e-12)
    pairs = sorted({tuple(sorted((i, j))) for i in high for j in range(len(neurons)) if i != j})
    print(f'Active-window control: {len(pairs)} pairs involving the {len(high)} highest-distance neurons.', flush=True)
    active_matrix = np.full_like(matrix, np.nan)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        answers = Parallel(n_jobs=cfg.workers, return_as='generator_unordered', batch_size=32)(
            delayed(solve_pair)(i, j, centers, active_weights, cfg.metric) for i, j in pairs)
        for i, j, cost, _ in answers:
            active_matrix[i, j] = active_matrix[j, i] = cost
    neurons['active_only_median_ot'] = np.nan
    neurons.loc[high, 'active_only_median_ot'] = np.nanmedian(active_matrix[high], axis=1)
    pd.DataFrame([dict(unit_a=neurons.unit_id.iloc[i], unit_b=neurons.unit_id.iloc[j],
                       original_ot=matrix[i, j], active_only_ot=active_matrix[i, j])
                  for i, j in pairs]).to_csv(output / 'active_window_control.csv', index=False)

    # Refine all outliers and representative partners to check compression sensitivity.
    partners = []
    for _, group in neurons.groupby(['region', 'predicted_cell_type']):
        ordered = group.sort_values('task_rate_hz')
        partners.append(int(ordered.index[len(ordered)//2]))
    selected = sorted(set(high) | set(partners))
    refined, weights, _ = quantize(values[selected], cfg.validation_representatives, cfg)
    lookup = {unit: i for i, unit in enumerate(selected)}
    validation = []
    for i in high:
        for j in partners:
            if i == j:
                continue
            a, b = lookup[i], lookup[j]
            cost, _ = transport_distance(refined[a], weights[a], refined[b], weights[b], cfg.metric)
            validation.append(dict(unit_a=neurons.unit_id.iloc[i], unit_b=neurons.unit_id.iloc[j],
                                   original_ot=matrix[i, j], refined_ot=cost, absolute_change=abs(cost-matrix[i, j])))
    validation = pd.DataFrame(validation)
    validation.to_csv(output / 'outlier_resolution_validation.csv', index=False)
    neurons.sort_values('median_ot', ascending=False).to_csv(output / 'neuron_diagnostics.csv', index=False)
    columns = ['unit_id', 'region', 'predicted_cell_type', 'median_ot', 'q10_ot', 'task_rate_hz',
               'silent_fraction', 'active_only_median_ot', 'decoder_label', 'qc_pre_opto',
               'pre_opto_isi_violations_ratio', 'snr', 'presence_ratio', 'waveform_duration_ms', 'depth']
    top = neurons.loc[high].sort_values('median_ot', ascending=False)
    top[columns].to_csv(output / 'high_ot_neurons.csv', index=False)
    summary_columns = ['median_ot', 'task_rate_hz', 'silent_fraction', 'pre_opto_isi_violations_ratio',
                       'snr', 'presence_ratio', 'waveform_duration_ms', 'mean_cosine_quantization_error']
    neurons.groupby('high_ot')[summary_columns].median().to_csv(output / 'group_medians.csv')
    pd.DataFrame(correlations).to_csv(output / 'correlations.csv', index=False)
    print(top[columns].to_string(index=False), flush=True)
    print(pd.DataFrame(correlations).to_string(index=False), flush=True)
    print(f'128-state validation: median/max cost change {validation.absolute_change.median():.4f}/{validation.absolute_change.max():.4f}', flush=True)
    print(f'Outlier median row distance: {top.median_ot.median():.4f} -> {top.active_only_median_ot.median():.4f} excluding silence', flush=True)
    plot_diagnostics(neurons, top, correlations, costs, matrix, output)


def plot_diagnostics(neurons, top, correlations, log_count_costs, matrix, output):
    palette = {'ACB': '#334b62', 'CP': '#c99419'}
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for region, group in neurons.groupby('region'):
        axes[0, 0].scatter(group.task_rate_hz, group.median_ot, c=palette[region], s=20, alpha=.7, label=region)
        axes[0, 1].scatter(group.silent_fraction*100, group.median_ot, c=palette[region], s=20, alpha=.7)
    axes[0, 0].scatter(top.task_rate_hz, top.median_ot, facecolors='none', edgecolors='#d43e4f',
                       s=75, linewidths=1.2, label='Top 5% median OT')
    axes[0, 1].scatter(top.silent_fraction*100, top.median_ot, facecolors='none', edgecolors='#d43e4f', s=75, linewidths=1.2)
    for row, offset in zip(top.head(3).itertuples(), [(-5, 12), (8, 4), (-22, -14)]):
        axes[0, 0].annotate(str(row.unit_id), (row.task_rate_hz, row.median_ot), xytext=offset, textcoords='offset points', fontsize=9)
    axes[0, 0].set(xscale='log', xlabel='Mean task-window firing rate (Hz)', ylabel='Median Euclidean OT to other neurons',
                   title=f'High-distance neurons fire frequently (ρ = {correlations[0]["spearman"]:.2f})')
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[0, 1].set(xlabel='Silent one-second windows (%)', ylabel='Median Euclidean OT to other neurons',
                   title='Outliers rarely have silent windows')
    upper = np.triu_indices(len(neurons), 1)
    density = axes[1, 0].hexbin(log_count_costs, matrix[upper], gridsize=55, mincnt=1, bins='log', cmap='viridis')
    fig.colorbar(density, ax=axes[1, 0], fraction=.04, pad=.02).set_label('Neuron pairs')
    axes[1, 0].set(xlabel='OT of log(1 + spike count) distributions', ylabel='Embedding Euclidean OT',
                   title=f'Count-only distances track embedding OT (ρ = {correlations[-1]["spearman"]:.2f})')
    for row in top.itertuples():
        axes[1, 1].plot([0, 1], [row.median_ot, row.active_only_median_ot], '-o', color=palette[row.region], alpha=.65, ms=4)
    axes[1, 1].set(xticks=[0, 1], xticklabels=['All task windows', 'Active windows only'],
                   ylabel='Median Euclidean OT to other neurons', title='Removing silence from both neurons lowers distances')
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Why are some untagged neurons far from almost everyone?', fontsize=17)
    fig.tight_layout(rect=(0, .075, 1, .95))
    fig.text(.07, .015, 'Outliers: top 5% by median OT (16 neurons; 15 untagged). Red circles mark these units.\n'
             'Active-only control retains the same embeddings/representatives and reweights windows with ≥1 spike; positive firing rates remain unmatched.\n'
             'Task: −1 to +1 s around cue; 303 neurons; descriptive associations from one recording.', fontsize=10)
    fig.savefig(output / 'high_ot_diagnostics.png', dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)
