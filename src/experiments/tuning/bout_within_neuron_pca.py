"""Within-neuron PCA, observed low/high responses, and fixed-axis trial trajectories."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.experiments.tuning.bout_pc1_trajectories import load_trial_responses, FAMILIES
from src.experiments.tuning.bout_block_pca import associations


def compare_temporal_bins(cfg, bin_size_ms):
    """Rebin both alignment segments before normalization, then refit within PCA.

    Averaging is linear: rebinned normalized vectors, renormalized afterward,
    equal rebinned raw vectors normalized afterward. Both alignment segments
    shrink by the same factor, so their relative length weighting is preserved.
    """
    parent = resolve(cfg.output)
    pca_cfg = OmegaConf.load(resolve(cfg.pca_config))
    original_ms = float(pca_cfg.bin_size_s)*1000
    ratio = bin_size_ms/original_ms
    factor = round(ratio)
    lengths = [round((b-a)/float(pca_cfg.bin_size_s)) for a, b in
               [pca_cfg.onset_window_s, pca_cfg.offset_window_s]]
    if factor < 1 or not np.isclose(ratio, factor) or any(n % factor for n in lengths):
        raise ValueError('New bins must be an integer multiple of source bins and divide both alignment windows.')
    output = parent / f'within_neuron_pca_{bin_size_ms:g}ms'
    output.mkdir(exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    previous = pd.read_csv(parent / 'within_neuron_pca/within_pca_summary.csv').set_index('condition')
    summaries, variance_rows = [], []
    for family in FAMILIES:
        with np.load(parent / 'cache' / f'{family}_pca.npz') as data:
            source, ids, block_ids = data['normalized_vectors'], data['unit_id'], data['block_id']
        assert source.shape[1] == sum(lengths)
        rebinned = source.reshape(len(source), -1, factor).mean(axis=-1)
        norm = np.linalg.norm(rebinned, axis=1)
        if not np.isfinite(rebinned).all() or np.any(norm <= 1e-12):
            raise ValueError(f'{family}: rebinning produced undefined vectors; a matched-support comparison is required.')
        x = rebinned/norm[:, None]
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-12)
        unique_ids, inverse = np.unique(ids, return_inverse=True)
        neuron_means = np.stack([x[ids == uid].mean(axis=0) for uid in unique_ids])
        centered = x-neuron_means[inverse]
        with threadpool_limits(limits=int(pca_cfg.cpu_threads)):
            model = PCA(svd_solver='full').fit(centered)
            scores = model.transform(centered)
        np.testing.assert_allclose(model.mean_, 0, atol=1e-12)
        np.testing.assert_allclose(model.inverse_transform(scores), centered, atol=1e-10)
        variance = model.explained_variance_ratio_
        np.testing.assert_allclose(variance.sum(), 1, atol=1e-10)
        cumulative = np.cumsum(variance)
        assert len(source) == previous.loc[family, 'valid_vectors']
        assert len(unique_ids) == previous.loc[family, 'n_neurons']
        summaries.append(dict(condition=family, source_bin_ms=original_ms, bin_ms=bin_size_ms,
                              n_neurons=len(unique_ids), valid_vectors=len(x), n_features=x.shape[1],
                              source_pc1=previous.loc[family, 'pc1'], pc1=variance[0],
                              first10=cumulative[9], pcs_for_50_percent=np.searchsorted(cumulative, .5)+1))
        variance_rows.extend(dict(condition=family, pc=i+1, within_variance_fraction=v,
                                  cumulative_within_variance=cumulative[i]) for i, v in enumerate(variance))
        np.savez_compressed(output / 'cache' / f'{family}_pca.npz', normalized_vectors=x,
                            unit_id=ids, block_id=block_ids, neuron_ids=unique_ids, neuron_means=neuron_means,
                            components=model.components_, mean=model.mean_, explained_variance_ratio=variance,
                            bin_size_ms=bin_size_ms)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / 'bin_width_comparison.csv', index=False)
    pd.DataFrame(variance_rows).to_csv(output / 'within_pca_variance.csv', index=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = np.arange(len(summary))
    for offset, column, color, label in [(-.18, 'source_pc1', '#8da5b9', f'{original_ms:g}-ms bins'),
                                         (.18, 'pc1', '#365d81', f'{bin_size_ms:g}-ms bins')]:
        bars = ax.bar(positions+offset, summary[column], width=.36, color=color, label=label)
        ax.bar_label(bars, labels=[f'{v:.1%}' for v in summary[column]], padding=5, fontsize=12)
    ax.set(xticks=positions, xticklabels=['Left reward', 'Right reward', 'Left omission', 'Right omission'],
           ylim=(0, summary[['source_pc1', 'pc1']].to_numpy().max()*1.25),
           ylabel='Within-neuron variance explained by PC1')
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False)
    fig.suptitle('PC1 variance after increasing the bin width', fontsize=20, y=.97)
    fig.text(.5, .89, 'December 10 · Same 105 neurons and five-trial blocks · Separate PCA per trial family', ha='center', fontsize=10)
    fig.subplots_adjust(left=.11, right=.97, bottom=.19, top=.82)
    fig.text(.5, .04, 'Same baseline subtraction, onset + offset concatenation, unit-length normalization, and neuron centering.\n'
             'Explained variance is measured in each representation; coarser bins remove fine-timescale variation.',
             ha='center', fontsize=10, linespacing=1.5)
    fig.savefig(output / 'pc1_bin_width_comparison.png', dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False), flush=True)
    print(output / 'pc1_bin_width_comparison.png', flush=True)


def run(cfg, bin_size_ms=None):
    parent = resolve(cfg.output)
    output = parent / ('within_neuron_pca' if bin_size_ms is None else f'within_neuron_pca_{bin_size_ms:g}ms')
    output.mkdir(exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    pca_cfg, points, ids, _, trials, responses, _, _ = load_trial_responses(cfg)
    metadata = points.drop_duplicates('unit_id').set_index('unit_id')
    block_table = pd.read_csv(parent / 'block_pc_scores.csv')
    size, n_pcs = int(cfg.block_trials), int(cfg.display_pcs)
    if size % 2 != 1:
        raise ValueError('An odd block size is required for centered trajectory windows.')
    with np.load(resolve(pca_cfg.output) / 'cache/onset_offset_response_vectors.npz') as data:
        times = [data['onset_times_s'], data['offset_times_s']]
    display_bin_ms = float(pca_cfg.bin_size_s)*1000 if bin_size_ms is None else bin_size_ms
    if bin_size_ms is not None:
        ratio = bin_size_ms/(float(pca_cfg.bin_size_s)*1000)
        factor = round(ratio)
        if factor < 1 or not np.isclose(ratio, factor) or any(len(t) % factor for t in times):
            raise ValueError('Bin width must divide both alignment windows and be an integer multiple of the source bins.')
        times = [t.reshape(-1, factor).mean(axis=1) for t in times]
        # Preserve the original per-alignment RMS weighting after merging bins.
        responses = responses.reshape(*responses.shape[:2], -1, factor).mean(axis=-1)*np.sqrt(factor)
    split = len(times[0])
    # Undo the alignment-length weighting only for the observed-Hz displays.
    hz_scale = np.r_[np.full(split, np.sqrt(split)), np.full(len(times[1]), np.sqrt(len(times[1])))]
    example_ids = ids[np.unique(np.linspace(0, len(ids)-1, min(12, len(ids))).round().astype(int))]
    variance_rows, summary_rows, scores_tables, trajectory_tables = [], [], [], []
    shape_rows, group_rows, association_tables, per_unit_rows, panels, associated_results = [], [], [], [], [], []
    for family in FAMILIES:
        selection = np.flatnonzero(trials.condition.eq(family))
        block_indices = selection[:len(selection)//size*size].reshape(-1, size)
        raw_blocks = responses[block_indices].mean(axis=1)
        magnitude = np.linalg.norm(raw_blocks, axis=-1)
        valid = np.isfinite(raw_blocks).all(axis=-1) & (magnitude > 1e-12)
        block_index, unit_index = np.nonzero(valid)
        x = raw_blocks[valid]/magnitude[valid, None]
        table = block_table.loc[block_table.condition.eq(family)].copy().reset_index(drop=True)
        np.testing.assert_array_equal(table.unit_id, ids[unit_index])
        np.testing.assert_array_equal(table.block_id, block_index+1)
        table['response_magnitude_hz'] = magnitude[valid]
        cache_path = (parent if bin_size_ms is None else output) / 'cache' / f'{family}_pca.npz'
        with np.load(cache_path) as previous:
            np.testing.assert_allclose(x, previous['normalized_vectors'], atol=1e-12)
        neuron_means = np.stack([x[unit_index == u].mean(axis=0) for u in range(len(ids))])
        centered = x-neuron_means[unit_index]
        if bin_size_ms is None:
            with threadpool_limits(limits=int(pca_cfg.cpu_threads)):
                model = PCA(svd_solver='full').fit(centered)
            components, mean, variance = model.components_, model.mean_, model.explained_variance_ratio_
        else:
            with np.load(cache_path) as fitted:
                np.testing.assert_array_equal(fitted['unit_id'], table.unit_id)
                np.testing.assert_array_equal(fitted['block_id'], table.block_id)
                np.testing.assert_allclose(fitted['bin_size_ms'], bin_size_ms)
                indices = pd.Index(fitted['neuron_ids']).get_indexer(ids)
                assert (indices >= 0).all()
                np.testing.assert_allclose(neuron_means, fitted['neuron_means'][indices], atol=1e-12)
                components, mean, variance = fitted['components'], fitted['mean'], fitted['explained_variance_ratio']
        scores = (centered-mean) @ components.T
        np.testing.assert_allclose(mean, 0, atol=1e-12)
        np.testing.assert_allclose(scores @ components+mean, centered, atol=1e-10)
        np.testing.assert_allclose(variance.sum(), 1, atol=1e-10)
        for u, uid in enumerate(ids):
            members = unit_index == u
            np.testing.assert_allclose(scores[members].mean(axis=0), 0, atol=1e-12)
            total = np.square(centered[members]).sum()
            for pc in range(n_pcs):
                per_unit_rows.append(dict(condition=family, unit_id=uid, pc=pc+1,
                                          within_variance_fraction=np.square(scores[members, pc]).sum()/total))
        for pc in range(n_pcs):
            table[f'pc{pc+1}'] = scores[:, pc]
        scores_tables.append(table)
        cumulative = np.cumsum(variance)
        variance_rows.extend(dict(condition=family, pc=i+1, within_variance_fraction=v,
                                  cumulative_within_variance=cumulative[i]) for i, v in enumerate(variance))
        summary_rows.append(dict(condition=family, n_neurons=len(ids), n_blocks=len(block_indices),
                                 valid_vectors=len(x), pc1=variance[0], first10=cumulative[n_pcs-1],
                                 pcs_for_50_percent=np.searchsorted(cumulative, .5)+1,
                                 pcs_for_80_percent=np.searchsorted(cumulative, .8)+1))
        if bin_size_ms is None:
            np.savez_compressed(output / 'cache' / f'{family}_pca.npz', unit_id=ids, neuron_means=neuron_means,
                                components=components, mean=mean, explained_variance_ratio=variance)
        linked = associations(table, n_pcs)
        # Centering sets every neuron-mean PC score to zero, so categorical mean-score
        # correlations would be meaningless numerical roundoff. Show only temporal covariates.
        linked.loc[~linked.level.eq('within_neuron_centered'), 'correlation'] = np.nan
        linked.insert(0, 'condition', family)
        association_tables.append(linked)
        associated_results.append((family, variance[:n_pcs], linked, len(x), len(block_indices)))
        family_shapes = {}
        for u, uid in enumerate(ids):
            locations = np.flatnonzero(unit_index == u)
            ordered = locations[np.argsort(scores[locations, 0], kind='stable')]
            tail_count = max(1, len(ordered)//5)
            for label, chosen in [('Low', ordered[:tail_count]), ('High', ordered[-tail_count:])]:
                blocks = block_index[chosen]
                curve = raw_blocks[blocks, u].mean(axis=0)*hz_scale
                family_shapes[(uid, label)] = curve
                group_rows.extend(dict(condition=family, unit_id=uid, group=label, block_id=int(b+1),
                                       pc1_score=float(scores[row, 0])) for b, row in zip(blocks, chosen))
                for alignment, time, values in [('Onset', times[0], curve[:split]), ('Offset', times[1], curve[split:])]:
                    shape_rows.extend(dict(condition=family, unit_id=uid, group=label, alignment=alignment,
                                           time_s=t, delta_rate_hz=value, n_blocks=tail_count)
                                      for t, value in zip(time, values))
        plot_examples(family, family_shapes, example_ids, metadata, times, variance[0], output, display_bin_ms)
        half = size//2
        windows = np.lib.stride_tricks.sliding_window_view(selection, size)
        rolled = responses[windows].mean(axis=1)
        norms = np.linalg.norm(rolled, axis=-1)
        normalized = np.full_like(rolled, np.nan)
        np.divide(rolled, norms[..., None], out=normalized, where=norms[..., None] > 1e-12)
        trajectory = (normalized-neuron_means[None, :, :]-mean) @ components[0]
        # Every fitted block must have exactly the same score when seen as a sliding window.
        np.testing.assert_allclose(trajectory[block_index*size, unit_index], scores[:, 0], atol=1e-10)
        centers = selection[half:len(selection)-half]
        for u, uid in enumerate(ids):
            part = trials.iloc[centers][['trial_index', 'condition_trial', 'onset_s']].copy()
            part['condition'], part['unit_id'], part['pc1_score'] = family, uid, trajectory[:, u]
            trajectory_tables.append(part)
        panels.append((family, trajectory.T, trials.condition_trial.iloc[centers].to_numpy(), variance))
        print(f'{family}: within PC1={variance[0]:.1%}; first {n_pcs}={cumulative[n_pcs-1]:.1%}; '
              f'50% needs {summary_rows[-1]["pcs_for_50_percent"]} PCs; '
              f'undefined rolling scores={np.isnan(trajectory).sum()}', flush=True)
    pd.DataFrame(variance_rows).to_csv(output / 'within_pca_variance.csv', index=False)
    pd.DataFrame(summary_rows).to_csv(output / 'within_pca_summary.csv', index=False)
    pd.DataFrame(per_unit_rows).to_csv(output / 'per_neuron_variance.csv', index=False)
    pd.concat(scores_tables, ignore_index=True).to_csv(output / 'block_pc_scores.csv', index=False)
    pd.concat(trajectory_tables, ignore_index=True).to_csv(output / 'rolling_pc1_scores.csv', index=False)
    pd.DataFrame(shape_rows).to_csv(output / 'observed_low_high_responses.csv', index=False)
    pd.DataFrame(group_rows).to_csv(output / 'low_high_block_membership.csv', index=False)
    pd.DataFrame(dict(row_rank=np.arange(1, len(ids)+1), unit_id=ids,
                      displayed_example=np.isin(ids, example_ids))).to_csv(output / 'row_order.csv', index=False)
    pd.concat(association_tables, ignore_index=True).to_csv(output / 'pc_feature_associations.csv', index=False)
    plot_variance(panels, output, n_pcs, display_bin_ms)
    plot_trajectories(panels, ids, output, display_bin_ms)
    plot_numeric_associations(associated_results, output)


def plot_variance(panels, output, count, bin_size_ms=20):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=.08, right=.91, bottom=.12, top=.82, hspace=.4, wspace=.42)
    maximum = max(p[3][0] for p in panels)*1.2
    for ax, (family, _, _, variance) in zip(axes.flat, panels):
        pcs = np.arange(1, count+1)
        ax.bar(pcs, variance[:count], color='#365d81')
        ax.set(title=family.replace('_', ' · ').upper(), xticks=pcs, ylim=(0, maximum), xlabel='PC',
               ylabel='Within-neuron variance explained')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        right = ax.twinx()
        right.plot(pcs, np.cumsum(variance[:count]), 'o-', color='#d67b23', ms=4)
        right.set(ylim=(0, 1), ylabel='Cumulative within-neuron variance')
        right.yaxis.set_major_formatter(PercentFormatter(1))
        right.tick_params(axis='y', colors='#a45815')
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle('PCA of changes within individual neurons', fontsize=23, y=.97)
    fig.text(.5, .90, 'December 10 · Separate PCA per trial family · Five-trial blocks · 105 CP/ACB neurons', ha='center')
    fig.text(.5, .03, 'Blue: individual PC. Orange: cumulative. Neuron means removed from normalized onset + offset vectors.\n'
             f'{bin_size_ms:g}-ms bins; no temporal smoothing. Explained variance is in-sample and includes sampling noise.', ha='center', linespacing=1.5)
    fig.savefig(output / 'within_pca_variance.png', dpi=180)
    plt.close(fig)


def plot_examples(family, shapes, ids, metadata, times, variance, output, bin_size_ms=20):
    fig, axes = plt.subplots(1, 2, figsize=(14, 11), sharey=True)
    fig.subplots_adjust(left=.14, right=.96, bottom=.13, top=.82, wspace=.16)
    colors = {'Low': '#2878b5', 'High': '#d64b36'}
    split = len(times[0])
    scales = {uid: max(np.max(np.abs(shapes[(uid, group)])) for group in colors) for uid in ids}
    for alignment, (ax, time) in enumerate(zip(axes, times)):
        for row, uid in enumerate(ids):
            scale = max(scales[uid], 1e-12)
            ax.axhline(row, color='#dddddd', lw=.5)
            for group, color in colors.items():
                curve = shapes[(uid, group)][:split] if alignment == 0 else shapes[(uid, group)][split:]
                ax.plot(time, row-curve/scale*.36, color=color, lw=.9, label=group if row == 0 else None)
            if alignment == 1:
                ax.text(1.01, row, f'±{scale:.1f}', transform=ax.get_yaxis_transform(), fontsize=8, va='center')
        ax.axvline(0, color='black', ls='--', lw=1.2)
        ax.set(xlim=(time[0], time[-1]), ylim=(len(ids)-.5, -.5),
               title=f'Bout {"onset" if alignment == 0 else "offset"} aligned',
               xlabel=f'Time from bout {"onset" if alignment == 0 else "offset"} (s)', yticks=np.arange(len(ids)))
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_yticklabels([f'{uid} · {metadata.loc[uid, "region"]}' for uid in ids])
    axes[0].set_ylabel('Neuron ID · region')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .89), ncol=2, frameon=False)
    fig.suptitle(f'{family.replace("_", " · ").upper()} · Observed responses at low and high PC1', fontsize=20, y=.98)
    fig.text(.5, .93, f'{bin_size_ms:g}-ms bins · PC1 explains {variance:.1%} · Lowest/highest 20% of blocks selected separately for each neuron', ha='center')
    fig.text(.985, .85, 'Hz span', ha='right', fontsize=9)
    fig.text(.5, .035, 'Actual baseline-subtracted firing rates; zero change is each row’s horizontal line. Positive changes point upward.\n'
             'Each row uses its own display scale (±Hz at right), shared across colors and alignments. No temporal smoothing.\n'
             '12 evenly spaced neurons in the existing row order; same examples across families. Selection and display use the same data.',
             ha='center', fontsize=10, linespacing=1.5)
    fig.savefig(output / f'{family}_observed_low_high.png', dpi=180)
    plt.close(fig)


def plot_trajectories(panels, ids, output, bin_size_ms=20):
    limit = max(np.nanmax(np.abs(p[1])) for p in panels)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#888888')
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    fig.subplots_adjust(left=.08, right=.86, bottom=.15, top=.80, hspace=.25, wspace=.14)
    for ax, (family, scores, centers, variance) in zip(axes.flat, panels):
        im = ax.imshow(scores, aspect='auto', interpolation='nearest', cmap=cmap, vmin=-limit, vmax=limit,
                       extent=[centers[0]-.5, centers[-1]+.5, len(ids)+.5, .5])
        ax.set(title=f'{family.replace("_", " · ").upper()} · PC1 {variance[0]:.1%}', yticks=[1, 25, 50, 75, len(ids)])
    fig.colorbar(im, cax=fig.add_axes([.89, .24, .018, .47]), label='Within-neuron PC1 score')
    fig.suptitle('Within-neuron response position across trials', fontsize=24, y=.97)
    fig.text(.5, .90, f'{bin_size_ms:g}-ms bins · Fixed axes fitted to five-trial blocks; trajectories use five-trial sliding averages', ha='center', fontsize=12)
    fig.supylabel('Neurons · same order in all panels', x=.015)
    fig.supxlabel('Same-family trial number · chronological', y=.09)
    fig.text(.5, .025, 'Gray: undefined zero-length response. No color saturation. Neighboring windows share four trials.\n'
             'PCs are fitted separately; signs and biological meanings are not matched between families.', ha='center', fontsize=10)
    fig.savefig(output / 'within_pc1_trajectories.png', dpi=180)
    plt.close(fig)


def plot_pc1_lines(cfg, bin_size_ms):
    """Display the saved heatmap scores without refitting or further smoothing."""
    output = resolve(cfg.output) / f'within_neuron_pca_{bin_size_ms:g}ms'
    table = pd.read_csv(output / 'rolling_pc1_scores.csv')
    table = table.loc[table.condition.eq('left_reward')]
    ids = pd.read_csv(output / 'row_order.csv').sort_values('row_rank').unit_id
    summary = pd.read_csv(output / 'within_pca_summary.csv').set_index('condition').loc['left_reward']
    scores = table.pivot(index='condition_trial', columns='unit_id', values='pc1_score').sort_index()
    assert set(scores.columns) == set(ids)
    scores = scores.loc[:, ids]
    assert len(ids) == int(summary.n_neurons)
    assert np.array_equal(np.diff(scores.index), np.ones(len(scores)-1))
    chronological = table.groupby('condition_trial').onset_s.first().sort_index()
    assert chronological.is_monotonic_increasing
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.subplots_adjust(left=.09, right=.98, bottom=.19, top=.82)
    ax.axhline(0, color='#555555', lw=.8, zorder=0)
    lines = ax.plot(scores.index, scores.to_numpy(), color='#365d81', lw=.8, alpha=.35)
    for line, uid in zip(lines, ids):
        np.testing.assert_allclose(line.get_ydata(), scores[uid], equal_nan=True)
    assert len(lines) == len(ids)
    ax.set(xlabel='Left-reward trial number · chronological', ylabel='Within-neuron PC1 score',
           xlim=(scores.index[0], scores.index[-1]))
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(14)
    ax.yaxis.label.set_size(14)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Left reward · PC1 position across trials', fontsize=24, y=.97)
    fig.text(.5, .89, f'{len(ids)} neurons · One line per neuron · {bin_size_ms:g}-ms bins · '
             f'PC1 explains {summary.pc1:.1%} of within-neuron variance', ha='center', fontsize=12)
    fig.text(.5, .045, 'Same scores as the heatmap; five-trial sliding averages, plotted at the middle trial.\n'
             'Neighboring windows share four trials. Gaps indicate undefined zero-length responses.',
             ha='center', fontsize=10, linespacing=1.5)
    path = output / 'left_reward_pc1_neuron_lines.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f'Saved {path} ({len(lines)} neuron lines; {scores.isna().sum().sum()} undefined scores).')


def plot_numeric_associations(results, output):
    from src.experiments.tuning.bout_block_pca import NUMERIC
    labels = [label for _, label in NUMERIC]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8))
    fig.subplots_adjust(left=.18, right=.90, bottom=.14, top=.84, hspace=.38, wspace=.18)
    for i, (ax, (family, variance, table, _, _)) in enumerate(zip(axes.flat, results)):
        values = table.pivot(index='feature', columns='pc', values='correlation').reindex(labels).to_numpy()
        im = ax.imshow(values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        for row, col in np.ndindex(values.shape):
            ax.text(col, row, f'{values[row,col]:.2f}', ha='center', va='center', fontsize=8)
        ax.set(title=family.replace('_', ' · ').upper(), xticks=np.arange(len(variance)),
               xticklabels=np.arange(1, len(variance)+1), xlabel='Within-neuron PC',
               yticks=np.arange(len(labels)), yticklabels=labels if i % 2 == 0 else [])
    fig.colorbar(im, cax=fig.add_axes([.93, .25, .014, .45]), label='Within-neuron Pearson correlation')
    fig.suptitle('What accompanies changes along the within-neuron PCs?', fontsize=20, y=.97)
    fig.text(.5, .03, 'Scores and covariates are centered within each neuron; correlations pool block-level deviations.\n'
             'Descriptive marginal associations, not independent effects, causal explanations, or significance tests.', ha='center', linespacing=1.5)
    fig.savefig(output / 'within_pc_feature_associations.png', dpi=180)
    plt.close(fig)


def plot_pc_tail_responses(cfg, bin_size_ms):
    """Compare low/high blocks within neurons, then give each paired neuron equal weight."""
    output = resolve(cfg.output) / f'within_neuron_pca_{bin_size_ms:g}ms'
    plot_output = output / 'paired_pc_responses'
    plot_output.mkdir(exist_ok=True)
    pca_cfg, _, ids, _, trials, responses, _, _ = load_trial_responses(cfg)
    with np.load(resolve(pca_cfg.output) / 'cache/onset_offset_response_vectors.npz') as data:
        times = [data['onset_times_s'], data['offset_times_s']]
    ratio = bin_size_ms/(float(pca_cfg.bin_size_s)*1000)
    factor = round(ratio)
    if factor < 1 or not np.isclose(ratio, factor) or any(len(t) % factor for t in times):
        raise ValueError('Bin width must be a source-bin multiple that divides both alignment windows.')
    times = [t.reshape(-1, factor).mean(axis=1) for t in times]
    responses = responses.reshape(*responses.shape[:2], -1, factor).mean(axis=-1)*np.sqrt(factor)
    split = len(times[0])
    hz_scale = np.r_[np.full(split, np.sqrt(split)), np.full(len(times[1]), np.sqrt(len(times[1])))]
    saved_scores = pd.read_csv(output / 'block_pc_scores.csv')
    size, n_pcs = int(cfg.block_trials), 10
    tail_fraction = float(cfg.pc_tail_fraction)
    if not 0 < tail_fraction <= .5:
        raise ValueError('pc_tail_fraction must be greater than zero and at most 0.5.')
    membership, summaries = [], []
    colors = {'Low': '#d64b36', 'High': '#2878b5'}
    for family in FAMILIES:
        selection = np.flatnonzero(trials.condition.eq(family))
        indices = selection[:len(selection)//size*size].reshape(-1, size)
        blocks = responses[indices].mean(axis=1)
        norms = np.linalg.norm(blocks, axis=-1)
        valid = np.isfinite(blocks).all(axis=-1) & (norms > 1e-12)
        block_index, unit_index = np.nonzero(valid)
        x = blocks[valid]/norms[valid, None]
        observed_hz = blocks[valid]*hz_scale
        with np.load(output / 'cache' / f'{family}_pca.npz') as model:
            np.testing.assert_allclose(model['normalized_vectors'], x, atol=1e-12)
            np.testing.assert_array_equal(model['unit_id'], ids[unit_index])
            np.testing.assert_array_equal(model['block_id'], block_index+1)
            lookup = pd.Index(model['neuron_ids']).get_indexer(ids[unit_index])
            assert (lookup >= 0).all()
            scores = (x-model['neuron_means'][lookup]-model['mean']) @ model['components'][:n_pcs].T
            variance = model['explained_variance_ratio'][:n_pcs]
        reference = saved_scores.loc[saved_scores.condition.eq(family)]
        np.testing.assert_array_equal(reference.unit_id, ids[unit_index])
        np.testing.assert_array_equal(reference.block_id, block_index+1)
        np.testing.assert_allclose(scores, reference[[f'pc{i+1}' for i in range(n_pcs)]], atol=1e-12)
        paired_units = [u for u in range(len(ids)) if (unit_index == u).sum() >= 2]
        if len(paired_units) < 2:
            raise ValueError(f'{family}: fewer than two neurons have paired low/high support.')
        fig, axes = plt.subplots(n_pcs, 2, figsize=(12, 22), sharex='col')
        fig.subplots_adjust(left=.13, right=.97, bottom=.075, top=.92, hspace=.24, wspace=.12)
        for pc in range(n_pcs):
            neuron_curves = {'Low': [], 'High': []}
            group_block_counts = []
            for u in paired_units:
                locations = np.flatnonzero(unit_index == u)
                order = locations[np.argsort(scores[locations, pc], kind='stable')]
                tail_count = max(1, int(len(order)*tail_fraction))
                low, high = order[:tail_count], order[-tail_count:]
                assert len(np.intersect1d(low, high)) == 0
                assert scores[low, pc].max() <= scores[high, pc].min()
                group_block_counts.append(tail_count)
                for group, selected in [('Low', low), ('High', high)]:
                    neuron_curves[group].append(observed_hz[selected].mean(axis=0))
                    membership.extend(dict(condition=family, pc=pc+1, group=group, unit_id=int(ids[u]),
                                           block_id=int(block_index[i]+1), pc_score=float(scores[i, pc])) for i in selected)
            neuron_curves = {group: np.stack(curves) for group, curves in neuron_curves.items()}
            np.testing.assert_allclose(neuron_curves['High'].mean(axis=0)-neuron_curves['Low'].mean(axis=0),
                                       (neuron_curves['High']-neuron_curves['Low']).mean(axis=0), atol=1e-12)
            bounds = []
            for group in ['Low', 'High']:
                means = neuron_curves[group].mean(axis=0)
                sd = neuron_curves[group].std(axis=0, ddof=1)
                bounds.extend([float((means-sd).min()), float((means+sd).max())])
                for col, (time, segment) in enumerate(zip(times, [slice(0, split), slice(split, None)])):
                    mean_curve, std_curve = means[segment], sd[segment]
                    ax = axes[pc, col]
                    ax.plot(time, mean_curve, color=colors[group], lw=1.6, label=f'{group} PC score')
                    ax.fill_between(time, mean_curve-std_curve, mean_curve+std_curve, color=colors[group], alpha=.18, linewidth=0)
                    summaries.extend(dict(condition=family, pc=pc+1, group=group, alignment=['onset', 'offset'][col],
                                          time_s=t, mean_delta_rate_hz=m, sd_delta_rate_hz=s,
                                          n_neurons=len(paired_units), n_selected_blocks=sum(group_block_counts),
                                          min_blocks_per_neuron=min(group_block_counts), max_blocks_per_neuron=max(group_block_counts))
                                     for t, m, s in zip(time, mean_curve, std_curve))
            lower, upper = min(bounds+[0]), max(bounds+[0])
            padding = max((upper-lower)*.08, .1)
            for col, ax in enumerate(axes[pc]):
                ax.set_ylim(lower-padding, upper+padding)
                ax.set_xlim(times[col][0]-bin_size_ms/2000, times[col][-1]+bin_size_ms/2000)
                ax.axhline(0, color='#999999', lw=.65, zorder=0)
                ax.axvline(0, color='black', ls='--', lw=1)
                ax.spines[['top', 'right']].set_visible(False)
                if col == 1:
                    ax.tick_params(labelleft=False)
            axes[pc, 0].set_ylabel(f'PC{pc+1}\n{variance[pc]:.1%}', fontsize=11)
        for col, alignment in enumerate(['onset', 'offset']):
            axes[0, col].set_title(f'Bout {alignment} aligned', fontsize=15, pad=12)
            axes[-1, col].set_xlabel(f'Time from bout {alignment} (s)', fontsize=12)
        fig.suptitle(f'{family.replace("_", " · ").upper()} · Paired low and high PC responses', fontsize=21, y=.987)
        fig.text(.5, .965, f'{bin_size_ms:g}-ms bins · Same {len(paired_units)} neurons in both groups · Within-neuron lowest/highest {tail_fraction:.0%}', ha='center', fontsize=11)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .955), ncol=2, frameon=False)
        fig.supylabel('Observed firing rate relative to baseline (Hz)', x=.025, fontsize=14)
        fig.text(.5, .025, f'Average the lowest/highest {tail_fraction:.0%} of five-trial blocks within each neuron, then average across neurons with equal weights.\n'
                 'Shading: ±1 sample SD across neuron-level means, not uncertainty of the mean or SD of paired differences.\n'
                 'PC percentages refer to within-neuron variance. Groups selected and displayed using the same data.',
                 ha='center', fontsize=10, linespacing=1.5)
        path = plot_output / f'{family}_pc1_to_10_low_high_mean_sd.png'
        fig.savefig(path, dpi=180)
        plt.close(fig)
        print(path, flush=True)
    pd.DataFrame(membership).to_csv(plot_output / 'pc_tail_response_membership.csv', index=False)
    pd.DataFrame(summaries).to_csv(plot_output / 'pc_tail_response_mean_sd.csv', index=False)
