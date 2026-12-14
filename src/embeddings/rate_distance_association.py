"""Association of neuron firing rate with mean distance to the population."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def correlations(frame):
    rate = frame.behavior_rate_hz.to_numpy()
    distance = frame.mean_cosine_distance.to_numpy()
    return dict(neurons=len(frame), spearman_rho=spearmanr(rate, distance).statistic,
                pearson_r=pearsonr(rate, distance).statistic,
                log_rate_pearson_r=pearsonr(np.log10(rate), distance).statistic)


def plot(frame, summary, epoch, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    selected = frame.loc[frame.epoch.eq(epoch)].copy()
    scores = summary.loc[summary.epoch.eq(epoch)].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    ax = axes[0]
    ax.scatter(selected.behavior_rate_hz, selected.mean_cosine_distance,
               s=14, alpha=.40, color='#2C729C', edgecolors='none', rasterized=True)
    selected['rate_bin'] = pd.qcut(selected.behavior_rate_hz, 10, duplicates='drop')
    medians = selected.groupby('rate_bin', observed=True)[['behavior_rate_hz', 'mean_cosine_distance']].median()
    ax.plot(medians.behavior_rate_hz, medians.mean_cosine_distance, 'o-',
            color='#C45C2F', lw=2, ms=5, label='Medians in 10 equal-count rate bins')
    ax.set(xlabel='Mean behavior firing rate (Hz)', ylabel='Mean cosine distance to all other neurons',
           title=f'Epoch {epoch} · one dot per neuron')
    ax.text(.04, .96, f'Spearman ρ = {scores.spearman_rho:.3f}\nPearson r = {scores.pearson_r:.3f}',
            transform=ax.transAxes, va='top', fontsize=12,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    ax = axes[1]
    for column, label, color in [('spearman_rho', 'Spearman ρ (rank association)', '#2C729C'),
                                 ('pearson_r', 'Pearson r (raw firing rate)', '#C45C2F')]:
        ax.plot(summary.epoch, summary[column], 'o-', ms=3, lw=1.7, color=color, label=label)
    ax.axhline(0, color='#999999', lw=.8, ls='--')
    ax.axvline(epoch, color='#999999', lw=.8, ls=':')
    ax.set(xlabel='Training epoch (0 = untrained)', ylabel='Correlation across neurons',
           title='Firing rate versus mean distance across training', ylim=(-.2, 1))
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
    fig.suptitle('Higher firing rate and distance from the neuron population', fontsize=18, y=.98)
    fig.text(.5, .905, f'{len(selected):,} CP/ACB neurons · 11 sessions · original 128D mean embeddings',
             ha='center', fontsize=11)
    fig.text(.07, .035,
             f'Each neuron: mean cosine distance to all {len(selected)-1:,} other neurons, excluding itself. '
             'Firing rate includes silent behavior bins.\n'
             'Same neurons and firing-rate estimates at every epoch. Bin medians describe the shape; they are not a fitted model.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.07, right=.98, top=.81, bottom=.19, wspace=.30)
    fig.savefig(output/f'epoch_{epoch:04d}_rate_distance_across_training.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(run_dir, epoch=10):
    run_dir = Path(run_dir).resolve()
    keys = ['recording_id', 'source_unit_row']
    distances = pd.read_csv(run_dir/'identity_distance_epochs/neuron_identity_distances.csv')
    rates = pd.read_csv(run_dir/'firing_rank_agreement/neuron_spearman_scores.csv')
    rates = rates.loc[rates.epoch.eq(epoch), keys+['behavior_rate_hz']]
    if rates.empty or rates.duplicated(keys).any() or distances.duplicated(['epoch']+keys).any():
        raise ValueError('Missing or duplicate neuron identities')
    frame = distances.merge(rates, on=keys, validate='many_to_one', how='left')
    if not np.isfinite(frame.behavior_rate_hz).all() or (frame.behavior_rate_hz <= 0).any():
        raise ValueError('Every neuron must have a positive finite firing rate')
    neuron_count = len(rates)
    if not frame.groupby('epoch').size().eq(neuron_count).all():
        raise ValueError('Neuron cohort differs across epochs')
    means = {}
    for grouping in ['session', 'animal']:
        same_count = frame[f'{grouping}_same_peers']
        different_count = frame[f'{grouping}_different_peers']
        if not (same_count+different_count).eq(neuron_count-1).all():
            raise ValueError('Peer counts must exclude self and include every other neuron')
        means[grouping] = (frame[f'{grouping}_same_distance']*same_count +
                           frame[f'{grouping}_different_distance']*different_count)/(neuron_count-1)
    np.testing.assert_allclose(means['session'], means['animal'], atol=1e-12, rtol=1e-12)
    frame['mean_cosine_distance'] = means['session']
    frame = frame[keys+['id', 'animal', 'session_label', 'epoch', 'behavior_rate_hz', 'mean_cosine_distance']]
    if not np.isfinite(frame.mean_cosine_distance).all():
        raise ValueError('Nonfinite mean distances')

    # Independent check against the previously saved full epoch-10 distance matrix.
    if epoch == 10:
        ward = run_dir/'identity_analysis/ward_all_sessions'
        order = pd.read_csv(ward/'ward_ordered_units.csv').sort_values('ward_order')
        matrix = np.load(ward/'ward_ordered_cosine_distances.npy')
        selected = order[keys].merge(frame.loc[frame.epoch.eq(epoch)], on=keys, validate='one_to_one')
        assert len(selected) == neuron_count and matrix.shape == (neuron_count, neuron_count)
        matrix_mean = (matrix.sum(axis=1, dtype=np.float64)-matrix.diagonal())/(neuron_count-1)
        np.testing.assert_allclose(selected.mean_cosine_distance, matrix_mean, atol=2e-7, rtol=0)

    summary = pd.DataFrame([dict(epoch=int(e), **correlations(g)) for e, g in frame.groupby('epoch')])
    by_session = pd.DataFrame([dict(epoch=int(e), recording_id=recording, **correlations(g))
                               for (e, recording), g in frame.groupby(['epoch', 'recording_id'])])
    output = run_dir/'rate_distance_association'
    output.mkdir(exist_ok=False)
    frame.to_csv(output/'neuron_rate_distances.csv', index=False)
    summary.to_csv(output/'correlations_by_epoch.csv', index=False)
    by_session.to_csv(output/'correlations_by_session.csv', index=False)
    plot(frame, summary, epoch, output)
    print(summary.loc[summary.epoch.isin([0, 1, 10, 20, 30, 40, 50])].to_string(index=False))
    print(f'Validated {len(frame):,} neuron/epoch rows against both identity partitions and the epoch-10 matrix.')
    print(f'Saved {output}')
