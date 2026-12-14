"""Compare neuron PC1 co-fluctuation with and without overlapping trial windows."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from src.data.io import resolve


def run(cfg, bin_size_ms):
    source = resolve(cfg.output) / f'within_neuron_pca_{bin_size_ms:g}ms'
    output = source / 'left_reward_pc1_correlations'
    output.mkdir(exist_ok=True)
    ids = pd.read_csv(source / 'row_order.csv').sort_values('row_rank').unit_id.to_numpy()
    rolling = pd.read_csv(source / 'rolling_pc1_scores.csv').query('condition == "left_reward"')
    blocks = pd.read_csv(source / 'block_pc_scores.csv').query('condition == "left_reward"')
    rolling = rolling.pivot(index='condition_trial', columns='unit_id', values='pc1_score').sort_index()
    blocks = blocks.pivot(index='block_id', columns='unit_id', values='pc1').sort_index()
    assert set(rolling.columns) == set(blocks.columns) == set(ids)
    rolling, blocks = rolling.loc[:, ids], blocks.loc[:, ids]
    membership = pd.read_csv(resolve(cfg.output) / 'block_trial_membership.csv').query('condition == "left_reward"')
    window = int(cfg.block_trials)
    assert window == 5 and membership.groupby('block_id').size().eq(window).all()
    assert not membership.trial_index.duplicated().any()
    block_centers = membership.groupby('block_id').condition_trial.median().reindex(blocks.index).to_numpy()
    # Each non-overlapping block is an existing sliding window on the same fixed axis.
    np.testing.assert_allclose(rolling.loc[block_centers], blocks, equal_nan=True, atol=1e-10)
    matrices, supports = [], []
    for table in [rolling, blocks]:
        assert table.std().gt(0).all()
        valid = table.notna().astype(int)
        support = (valid.T @ valid).to_numpy()
        assert support.min() >= 3
        corr = table.corr(method='pearson', min_periods=3).to_numpy()
        assert np.isfinite(corr).all()
        np.testing.assert_allclose(corr, corr.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(corr), 1)
        matrices.append(np.clip(corr, -1, 1))
        supports.append(support)
    distance = 1-matrices[0]
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance), method='average', optimal_ordering=True)
    order = leaves_list(tree)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(ids)))
    pd.DataFrame({'hierarchical_rank': np.arange(1, len(ids)+1), 'unit_id': ids[order]}).to_csv(
        output / 'neuron_order.csv', index=False)
    pairs = np.triu_indices(len(ids), k=1)
    pair_table = pd.DataFrame({'unit_id_a': ids[pairs[0]], 'unit_id_b': ids[pairs[1]],
                              'sliding_r': matrices[0][pairs], 'nonoverlapping_r': matrices[1][pairs],
                              'shared_sliding_windows': supports[0][pairs],
                              'shared_nonoverlapping_blocks': supports[1][pairs]})
    pair_table.to_csv(output / 'pairwise_correlations.csv', index=False)
    x, y = pair_table.sliding_r.to_numpy(), pair_table.nonoverlapping_r.to_numpy()
    strong = x >= .5
    summary = pd.DataFrame([dict(
        n_neurons=len(ids), n_pairs=len(x), sliding_windows=len(rolling), nonoverlapping_blocks=len(blocks),
        min_shared_blocks=supports[1][pairs].min(), max_shared_blocks=supports[1][pairs].max(),
        matrix_pearson_r=np.corrcoef(x, y)[0, 1], matrix_spearman_r=spearmanr(x, y).statistic,
        median_absolute_r_change=np.median(np.abs(x-y)),
        mean_absolute_r_change=np.mean(np.abs(x-y)),
        sliding_median_r=np.median(x), nonoverlapping_median_r=np.median(y),
        sliding_pairs_r_ge_0_5=strong.sum(),
        strong_pairs_still_positive=np.count_nonzero(y[strong] > 0),
        strong_pairs_still_r_ge_0_5=np.count_nonzero(y[strong] >= .5))])
    summary.to_csv(output / 'comparison_summary.csv', index=False)
    plot_comparison(rolling, blocks, matrices, order, block_centers, output)
    plot_pair_agreement(x, y, float(summary.matrix_pearson_r.iloc[0]), output)
    print(summary.to_string(index=False))
    print(f'Saved figures and pairwise results to {output}')


def plot_comparison(rolling, blocks, matrices, order, block_centers, output):
    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 4, width_ratios=[1, .035, 1.75, .035],
                           left=.065, right=.95, bottom=.10, top=.94, wspace=.28, hspace=.28)
    score_limit = max(np.nanmax(np.abs(table.to_numpy())) for table in [rolling, blocks])
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#888888')
    n = len(order)
    ticks = [1, 25, 50, 75, n]
    correlation_axes, score_axes = [], []
    for row, (table, corr, centers, label) in enumerate(zip(
            [rolling, blocks], matrices, [rolling.index.to_numpy(), block_centers],
            ['Sliding five-trial windows', 'Non-overlapping five-trial blocks'])):
        ax = fig.add_subplot(grid[row, 0])
        correlation_axes.append(ax)
        im = ax.imshow(corr[np.ix_(order, order)], vmin=-1, vmax=1, cmap='RdBu_r',
                       interpolation='nearest', aspect='auto', extent=[.5, n+.5, n+.5, .5])
        ax.set(title=f'{label}\nPairwise Pearson r', xlabel='Neuron · hierarchical order',
               ylabel='Neuron · same hierarchical order', xticks=ticks, yticks=ticks)
        ax = fig.add_subplot(grid[row, 2])
        score_axes.append(ax)
        half_width = .5 if row == 0 else 2.5
        scores = ax.imshow(table.to_numpy()[:, order].T, cmap=cmap, vmin=-score_limit, vmax=score_limit,
                           interpolation='nearest', aspect='auto',
                           extent=[centers[0]-half_width, centers[-1]+half_width, n+.5, .5])
        ax.set(title=f'{label}\nPC1 trajectories', xlabel='Left-reward trial number · chronological',
               yticks=ticks, xlim=(.5, rolling.index.max()+.5))
        ax.tick_params(axis='y', labelleft=False, length=0)
    fig.colorbar(im, cax=fig.add_subplot(grid[:, 1]), label='Pearson r')
    fig.colorbar(scores, cax=fig.add_subplot(grid[:, 3]), label='PC1 score')
    fig.align_ylabels(correlation_axes)
    fig.text(.5, .025, 'One neuron order throughout: average linkage on 1 − r from sliding windows. '
             'Gray: undefined PC1 score.', ha='center', fontsize=11)
    fig.savefig(output / 'correlations_and_trajectories.png', dpi=180)
    plt.close(fig)


def plot_pair_agreement(x, y, agreement, output):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(x, y, s=6, alpha=.18, color='#365d81', edgecolors='none', rasterized=True)
    ax.plot([-1, 1], [-1, 1], color='#666666', ls='--', lw=1)
    ax.axhline(0, color='#dddddd', lw=.7)
    ax.axvline(0, color='#dddddd', lw=.7)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal',
           xlabel='Neuron-pair r · sliding windows', ylabel='Neuron-pair r · non-overlapping blocks',
           title=f'Left reward · {len(x):,} neuron pairs\nCorrelation between pairwise r values: {agreement:.2f}')
    ax.spines[['top', 'right']].set_visible(False)
    fig.subplots_adjust(left=.16, right=.96, top=.86, bottom=.17)
    fig.text(.5, .035, 'Same underlying trials; this is an overlap-sensitivity check,\nnot independent validation.',
             ha='center', fontsize=10)
    fig.savefig(output / 'pairwise_correlation_agreement.png', dpi=180)
    plt.close(fig)
