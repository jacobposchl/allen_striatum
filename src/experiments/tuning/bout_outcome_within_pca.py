"""Reward and omission within-neuron PCAs with observed response examples."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.experiments.tuning.bout_pc1_trajectories import load_trial_responses


def run(cfg, bin_size_ms):
    output = resolve(cfg.output) / f'outcome_within_neuron_pca_{bin_size_ms:g}ms'
    output.mkdir(exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    pca_cfg, _, ids, _, trials, responses, _, _ = load_trial_responses(cfg)
    with np.load(resolve(pca_cfg.output) / 'cache/onset_offset_response_vectors.npz') as cached:
        times = [cached['onset_times_s'], cached['offset_times_s']]
    ratio = bin_size_ms/(float(pca_cfg.bin_size_s)*1000)
    factor = round(ratio)
    if factor < 1 or not np.isclose(factor, ratio) or any(len(t) % factor for t in times):
        raise ValueError('Bin width must be a source-bin multiple dividing both alignment windows.')
    responses = responses.reshape(*responses.shape[:2], -1, factor).mean(axis=-1)*np.sqrt(factor)
    times = [t.reshape(-1, factor).mean(axis=1) for t in times]
    hz_scale = np.concatenate([np.full(len(t), np.sqrt(len(t))) for t in times])
    size, fraction = int(cfg.block_trials), float(cfg.pc_tail_fraction)
    assert size % 2 == 1 and 0 < fraction <= .5
    assert trials.onset_s.is_monotonic_increasing
    panels, summaries, score_tables, trajectory_tables, curve_rows, member_rows, trial_rows = [], [], [], [], [], [], []
    for outcome in ['reward', 'omission']:
        selection = np.flatnonzero(trials.condition.str.endswith('_'+outcome))
        family_trials = trials.iloc[selection].copy()
        family_trials['outcome_trial'] = np.arange(1, len(selection)+1)
        family_trials['outcome'] = outcome
        family_trials['fit_block_id'] = np.where(np.arange(len(selection)) < len(selection)//size*size,
                                                 np.arange(len(selection))//size+1, np.nan)
        trial_rows.append(family_trials)
        block_indices = selection[:len(selection)//size*size].reshape(-1, size)
        assert len(np.unique(block_indices)) == block_indices.size
        raw_blocks = responses[block_indices].mean(axis=1)
        magnitude = np.linalg.norm(raw_blocks, axis=-1)
        valid = np.isfinite(raw_blocks).all(axis=-1) & (magnitude > 1e-12)
        block_index, unit_index = np.nonzero(valid)
        normalized = raw_blocks[valid]/magnitude[valid, None]
        np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), 1)
        assert set(unit_index) == set(range(len(ids)))
        neuron_means = np.stack([normalized[unit_index == u].mean(axis=0) for u in range(len(ids))])
        centered = normalized-neuron_means[unit_index]
        with threadpool_limits(limits=int(pca_cfg.cpu_threads)):
            model = PCA(svd_solver='full').fit(centered)
            scores = model.transform(centered)
        np.testing.assert_allclose(model.mean_, 0, atol=1e-12)
        np.testing.assert_allclose(model.inverse_transform(scores), centered, atol=1e-10)
        np.testing.assert_allclose(model.explained_variance_ratio_.sum(), 1)
        for u in range(len(ids)):
            np.testing.assert_allclose(scores[unit_index == u].mean(axis=0), 0, atol=1e-12)
        windows = np.lib.stride_tricks.sliding_window_view(selection, size)
        rolled = responses[windows].mean(axis=1)
        norms = np.linalg.norm(rolled, axis=-1)
        rolled_normalized = np.full_like(rolled, np.nan)
        np.divide(rolled, norms[..., None], out=rolled_normalized, where=norms[..., None] > 1e-12)
        trajectory = (rolled_normalized-neuron_means[None, :, :]-model.mean_) @ model.components_[0]
        np.testing.assert_allclose(trajectory[block_index*size, unit_index], scores[:, 0], atol=1e-10)
        centers = np.arange(size//2+1, len(selection)-size//2+1)
        assert len(centers) == len(trajectory)
        for u, uid in enumerate(ids):
            table = family_trials.iloc[centers-1][['trial_index', 'outcome_trial', 'onset_s']].copy()
            table['outcome'], table['unit_id'], table['pc1_score'] = outcome, uid, trajectory[:, u]
            trajectory_tables.append(table)
        block_table = pd.DataFrame(dict(outcome=outcome, block_id=block_index+1, unit_id=ids[unit_index],
                                       pc1=scores[:, 0], pc2=scores[:, 1], response_magnitude_hz=magnitude[valid]))
        score_tables.append(block_table)
        observed_hz = raw_blocks[valid]*hz_scale
        paired = {'Low': [], 'High': []}
        tail_counts = []
        for u, uid in enumerate(ids):
            locations = np.flatnonzero(unit_index == u)
            order = locations[np.argsort(scores[locations, 0], kind='stable')]
            count = max(1, int(len(order)*fraction))
            low, high = order[:count], order[-count:]
            assert len(order) >= 2 and not np.intersect1d(low, high).size
            assert scores[low, 0].max() <= scores[high, 0].min()
            tail_counts.append(count)
            for group, chosen in [('Low', low), ('High', high)]:
                curve = observed_hz[chosen].mean(axis=0)
                paired[group].append(curve)
                member_rows.extend(dict(outcome=outcome, unit_id=uid, group=group,
                                        block_id=int(block_index[i]+1), pc1=float(scores[i, 0])) for i in chosen)
                split = len(times[0])
                for alignment, time, values in zip(['onset', 'offset'], times, [curve[:split], curve[split:]]):
                    curve_rows.extend(dict(outcome=outcome, unit_id=uid, group=group, alignment=alignment,
                                           time_s=t, delta_rate_hz=value, n_blocks=count)
                                      for t, value in zip(time, values))
        paired = {key: np.stack(value) for key, value in paired.items()}
        assert paired['Low'].shape == paired['High'].shape == (len(ids), responses.shape[-1])
        np.testing.assert_allclose(paired['High'].mean(axis=0)-paired['Low'].mean(axis=0),
                                   (paired['High']-paired['Low']).mean(axis=0), atol=1e-12)
        variance = model.explained_variance_ratio_
        summaries.append(dict(outcome=outcome, n_neurons=len(ids), n_trials=len(selection),
                              n_fit_blocks=len(block_indices), n_fit_vectors=len(scores),
                              trailing_trials_not_in_fit=len(selection) % size, n_sliding_windows=len(windows),
                              undefined_sliding_scores=np.isnan(trajectory).sum(),
                              pc1_variance=variance[0], pc2_variance=variance[1], first10_variance=variance[:10].sum(),
                              min_tail_blocks=min(tail_counts), max_tail_blocks=max(tail_counts)))
        np.savez_compressed(output / 'cache' / f'{outcome}_pca.npz',
                            normalized_vectors=normalized, unit_id=ids[unit_index], block_id=block_index+1,
                            neuron_ids=ids, neuron_means=neuron_means, components=model.components_,
                            mean=model.mean_, explained_variance_ratio=variance, bin_size_ms=bin_size_ms,
                            onset_times_s=times[0], offset_times_s=times[1])
        panels.append(dict(outcome=outcome, trajectory=trajectory.T, centers=centers,
                           scores=scores[:, :2], variance=variance, paired=paired))
        print(f'{outcome}: {len(selection)} trials, {len(block_indices)} fit blocks, '
              f'PC1 {variance[0]:.1%}, PC2 {variance[1]:.1%}', flush=True)
    pd.DataFrame(summaries).to_csv(output / 'pca_summary.csv', index=False)
    pd.concat(score_tables, ignore_index=True).to_csv(output / 'block_pc_scores.csv', index=False)
    pd.concat(trajectory_tables, ignore_index=True).to_csv(output / 'rolling_pc1_scores.csv', index=False)
    pd.concat(trial_rows, ignore_index=True).to_csv(output / 'trial_membership.csv', index=False)
    pd.DataFrame(member_rows).to_csv(output / 'low_high_block_membership.csv', index=False)
    pd.DataFrame(curve_rows).to_csv(output / 'paired_observed_responses.csv', index=False)
    pd.DataFrame(dict(row_rank=np.arange(1, len(ids)+1), unit_id=ids)).to_csv(output / 'row_order.csv', index=False)
    plot_slide(panels, times, ids, bin_size_ms, output)


def plot_slide(panels, times, ids, bin_size_ms, output):
    fig = plt.figure(figsize=(20, 11.25))
    grid = fig.add_gridspec(3, 2, left=.065, right=.92, bottom=.085, top=.89,
                           height_ratios=[1.35, 1, .9], hspace=.63, wspace=.21)
    cmap = plt.get_cmap('RdBu').copy()
    cmap.set_bad('#888888')
    limit = max(np.nanmax(np.abs(p['trajectory'])) for p in panels)
    limit = max(limit, max(np.abs(p['scores'][:, 0]).max() for p in panels))
    response_axes = []
    response_bounds = []
    for col, panel in enumerate(panels):
        variance = panel['variance']
        ax = fig.add_subplot(grid[0, col])
        centers = panel['centers']
        im = ax.imshow(panel['trajectory'], cmap=cmap, vmin=-limit, vmax=limit, aspect='auto',
                       interpolation='nearest', extent=[centers[0]-.5, centers[-1]+.5, len(ids)+.5, .5])
        ax.set(title=f'{panel["outcome"].title()} · PC1 {variance[0]:.1%}',
               xlabel='Same-outcome trial number · chronological', yticks=[1, 25, 50, 75, len(ids)])
        ax.title.set_size(18)
        if col == 0:
            ax.set_ylabel('Neurons · same order', fontsize=12)
        ax = fig.add_subplot(grid[1, col])
        scores = panel['scores']
        ax.scatter(scores[:, 0], scores[:, 1], c=scores[:, 0], cmap=cmap, vmin=-limit, vmax=limit,
                   s=6, alpha=.4, edgecolors='none')
        ax.set(xlabel=f'PC1 ({variance[0]:.1%})', ylabel=f'PC2 ({variance[1]:.1%})',
               title='One point = one neuron × five-trial block')
        ax.spines[['top', 'right']].set_visible(False)
        subgrid = grid[2, col].subgridspec(1, 2, wspace=.18)
        for alignment, (time, segment) in enumerate(zip(times, [slice(0, len(times[0])), slice(len(times[0]), None)])):
            ax = fig.add_subplot(subgrid[0, alignment])
            response_axes.append(ax)
            for group, color in [('Low', '#d64b36'), ('High', '#2878b5')]:
                curves = panel['paired'][group][:, segment]
                mean, sd = curves.mean(axis=0), curves.std(axis=0, ddof=1)
                keep = (time >= -.5) & (time <= .5)
                response_bounds.extend([np.min((mean-sd)[keep]), np.max((mean+sd)[keep])])
                ax.plot(time, mean, color=color, lw=1.8, label=f'{group} PC1')
                ax.fill_between(time, mean-sd, mean+sd, color=color, alpha=.17, lw=0)
            ax.axhline(0, color='#999999', lw=.6, zorder=0)
            ax.axvline(0, color='#777777', lw=.8, ls='--', zorder=0)
            ax.set(xlim=(-.5, .5), xticks=[-.5, 0, .5],
                   xlabel=f'From bout {"onset" if alignment == 0 else "offset"} (s)')
            ax.spines[['top', 'right']].set_visible(False)
            if alignment == 0:
                ax.set_ylabel('Rate − baseline (Hz)')
            else:
                ax.tick_params(labelleft=False)
    lower, upper = min(response_bounds+[0]), max(response_bounds+[0])
    pad = max(.1, (upper-lower)*.05)
    for ax in response_axes:
        ax.set_ylim(lower-pad, upper+pad)
    fig.colorbar(im, cax=fig.add_axes([.945, .47, .01, .39]), label='PC1 score · low → high')
    fig.suptitle('Within-neuron response variation · reward and omission', fontsize=25, y=.985)
    fig.text(.5, .94, f'{bin_size_ms:g}-ms bins · {len(ids)} CP/ACB neurons · Left + right pooled · '
             'Separate outcome PCAs; five-trial fits and sliding trajectories', ha='center', fontsize=12)
    fig.legend(*response_axes[0].get_legend_handles_labels(), loc='lower center',
               bbox_to_anchor=(.5, .015), ncol=2, frameon=False, fontsize=12)
    fig.text(.065, .016, 'Paired responses: lowest/highest 20% within each neuron; shading ±1 SD.', fontsize=10)
    fig.text(.92, .016, 'Gray: undefined score. Outcome PC axes fitted independently.', ha='right', fontsize=10)
    path = output / 'reward_omission_within_neuron_pca_slide.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)
