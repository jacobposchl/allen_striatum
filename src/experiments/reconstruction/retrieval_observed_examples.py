"""Recorded neighbor heatmaps and the exact correlation inputs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from src.experiments.reconstruction.response_retrieval import masked_smooth, response_scores


SEARCH_TITLES = {'same_neuron': 'Same neuron · Different trials',
                 'same_trial': 'Different neurons · Same trial',
                 'different_both': 'Different neurons · Different trials'}


def score_rows(anchor, neighbors, mask):
    """Display precisely the centered vectors used for the saved pooled score."""
    a = anchor[mask]
    a = a - a.mean()
    a /= np.linalg.norm(a)
    b = neighbors[:, mask]
    b = b - b.mean(1, keepdims=True)
    norms = np.linalg.norm(b, axis=1)
    b = b[norms > 1e-10] / norms[norms > 1e-10, None]
    pooled = b.mean(0)
    pooled /= np.linalg.norm(pooled)
    display = np.full((2, len(mask)), np.nan)
    # Unit norm becomes a within-row z-score after multiplying by sqrt(number of bins).
    display[:, mask] = np.stack([a, pooled]) * np.sqrt(mask.sum())
    return display, float(a @ pooled)


def plot_example(search, anchor, selections, raw_counts, observed, anchor_curve, mask,
                 units, trials, output, sigma_ms, saved_scores, dpi):
    n_units = len(units)
    at, an = divmod(anchor, n_units)
    methods = ['joint', 'glm']
    fig = plt.figure(figsize=(16, 8.5), layout='constrained')
    grid = fig.add_gridspec(2, 3, height_ratios=[5.3, 1.7], width_ratios=[1, 1, .035])
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    score_axes = [fig.add_subplot(grid[1, i]) for i in range(2)]
    all_rows = np.unique(np.concatenate([[anchor], *selections.values()]))
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=float(observed[all_rows].max()))
    conditions = {'left_reward': 'LR', 'right_reward': 'RR', 'left_omission': 'LO', 'right_omission': 'RO'}
    records = []
    for column, method in enumerate(methods):
        selected = np.r_[anchor, selections[method]]
        neuron = selected % n_units
        trial = selected // n_units
        labels = []
        for rank, (index, t, n) in enumerate(zip(selected, trial, neuron)):
            spikes = int(raw_counts[index].sum())
            label = f"{'A' if rank == 0 else rank}  U{units.iloc[n].id} · T{trials.iloc[t].stored_trial_index + 1} · {conditions[trials.iloc[t].condition]} · {spikes} sp"
            labels.append(label)
            records.append(dict(search=search, method=method, anchor_index=anchor, rank=rank,
                point_index=index, unit_id=units.iloc[n].id, stored_trial_index=trials.iloc[t].stored_trial_index,
                condition=trials.iloc[t].condition, spikes=spikes))
        ax = axes[column]
        im = ax.imshow(observed[selected], aspect='auto', origin='upper', interpolation='nearest',
                       extent=(-.5, 3, 10.5, -.5), cmap='Reds', norm=norm)
        ax.set_yticks(np.arange(11), labels, fontsize=9)
        ax.tick_params(axis='y', length=0)
        ax.axhline(.5, color='black', lw=1.2)
        ax.axvline(0, color='#369347', lw=1)
        ax.set_xticks([-.5, 0, .5, 1, 1.5, 2, 2.5, 3])
        ax.set_title('Joint-selected neighbors' if method == 'joint' else 'GLM-selected neighbors', fontsize=15)
        ax.set_xlabel('Time from lick-bout onset (s)', fontsize=11)
        display, r = score_rows(anchor_curve, observed[selections[method]], mask)
        old = saved_scores.loc[method]
        np.testing.assert_allclose(r, old.pooled_r, atol=1e-12)
        pairwise, pooled, valid = response_scores(anchor_curve, observed[selections[method]], mask, 8)
        np.testing.assert_allclose([pairwise, pooled], [old.pairwise_r, old.pooled_r], atol=1e-12)
        ax = score_axes[column]
        cmap = plt.get_cmap('RdBu_r').copy()
        cmap.set_bad('#bdbdbd')
        sim = ax.imshow(display, aspect='auto', origin='upper', interpolation='nearest',
                        extent=(-.5, 3, 1.5, -.5), cmap=cmap, vmin=-3, vmax=3)
        ax.set_yticks([0, 1], ['Scored anchor', 'Scored neighbor mean'], fontsize=10)
        ax.set_xticks([-.5, 0, .5, 1, 1.5, 2, 2.5, 3])
        score_title = 'Full-window score' if mask.all() else 'Exact score inputs'
        ax.set_title(f'{score_title} · r = {r:.2f}', fontsize=12)
        ax.set_xlabel('All 35 time bins included' if mask.all() else 'Gray = bins excluded from the score', fontsize=10)
    bar = fig.colorbar(im, cax=fig.add_subplot(grid[0, 2]))
    ticks = np.array([0, .1, .25, .5, 1, 2, 4, 8, 16, 32, 64])
    ticks = ticks[ticks <= norm.vmax]
    bar.set_ticks(ticks)
    bar.set_ticklabels([f'{v:g}' for v in ticks])
    bar.set_label('Observed spikes / 100-ms bin (log color scale)', fontsize=11)
    bar = fig.colorbar(sim, cax=fig.add_subplot(grid[1, 2]), ticks=[-3, 0, 3])
    bar.set_label('Row z-score', fontsize=10)
    fig.suptitle(f'December 10 · {SEARCH_TITLES[search]}\n'
                 f'Anchor A: Unit {units.iloc[an].id}, trial {trials.iloc[at].stored_trial_index + 1} · '
                 f'Recorded spikes · {sigma_ms:g}-ms temporal smoothing', fontsize=16)
    path = output / f'{search}_observed_neighbors.png'
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(path.resolve(), flush=True)
    return records


def run(cfg):
    source, benchmark = Path(cfg.source), Path(cfg.output)
    full_window = cfg.get('score_scope') == 'full_window'
    neighbor_source = Path(cfg.get('neighbor_source', cfg.output))
    output = benchmark / 'observed_examples'
    output.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(benchmark / 'anchor_scores.csv')
    neighbors = pd.read_csv(neighbor_source / 'retrieved_neighbors.csv')
    previous_examples = pd.read_csv(neighbor_source / 'observed_examples/selected_examples.csv').set_index('search') if full_window else None
    units = pd.read_csv(source / 'glm_reconstruction_benchmark/units.csv')
    trials = pd.read_csv(source / 'glm_reconstruction_benchmark/validation_trials.csv')
    with np.load(source / 'glm_reconstruction_benchmark/cache/validation_predictions.npz') as cached:
        counts = cached['bin_counts'].astype(float).reshape(-1, 35)
        hidden = cached['mask'].reshape(-1, 35).astype(bool)
    sigma = cfg.smoothing_ms / 100
    observed = gaussian_filter1d(counts, sigma, axis=-1)
    selection_rows, detail_rows = [], []
    for search in SEARCH_TITLES:
        current = scores[scores.search.eq(search)]
        supported = current.pivot(index='anchor_index', columns='method', values='pooled_r').dropna()
        supported = supported.loc[counts[supported.index].sum(1) >= 6]
        medians = supported[['joint', 'glm']].median()
        if full_window:
            anchor = int(previous_examples.loc[search].anchor_index)
        else:
            comparable = supported[abs(supported.joint - supported.glm) <= .05]
            if comparable.empty:
                raise ValueError(f'No supported examples with comparable scores: {search}')
            distance = (comparable[['joint', 'glm']] - medians).pow(2).sum(1)
            anchor = int(distance.idxmin())
        selected_scores = current[current.anchor_index.eq(anchor)].set_index('method')
        selected_neighbors = neighbors[neighbors.search.eq(search) & neighbors.anchor_index.eq(anchor)]
        selections = {}
        for method in ['joint', 'glm']:
            rows = selected_neighbors[selected_neighbors.method.eq(method)].sort_values('rank')
            np.testing.assert_array_equal(rows['rank'], np.arange(1, 11))
            indices = rows.neighbor_index.to_numpy()
            np.testing.assert_array_equal(units.iloc[indices % len(units)].id, rows.neighbor_unit_id)
            np.testing.assert_array_equal(trials.iloc[indices // len(units)].stored_trial_index,
                                          rows.neighbor_stored_trial_index)
            selections[method] = indices
        anchor_curve = observed[anchor] if full_window else masked_smooth(counts[[anchor]], hidden[[anchor]], sigma)[0]
        score_mask = np.ones(35, dtype=bool) if full_window else hidden[anchor]
        detail_rows.extend(plot_example(search, anchor, selections, counts, observed, anchor_curve,
            score_mask, units, trials, output, cfg.smoothing_ms, selected_scores, int(cfg.dpi)))
        selection_rows.append(dict(search=search, anchor_index=anchor,
            joint_pooled_r=selected_scores.loc['joint'].pooled_r,
            glm_pooled_r=selected_scores.loc['glm'].pooled_r,
            median_anchor_joint_r=medians.joint, median_anchor_glm_r=medians.glm,
            selection='Same anchor and exact same neighbors as the previous displayed example; no reselection.' if full_window else
                      'All-method-supported anchor with >=6 observed spikes, |joint-GLM pooled r| <=0.05, closest to median joint/GLM anchor scores.'))
    pd.DataFrame(selection_rows).to_csv(output / 'selected_examples.csv', index=False)
    pd.DataFrame(detail_rows).to_csv(output / 'displayed_neighbors.csv', index=False)
