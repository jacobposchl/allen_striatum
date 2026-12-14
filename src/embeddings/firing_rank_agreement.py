"""Per-neuron agreement of embedding distance and firing correlation across epochs."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr

from src.common.checkpoints import load_checkpoint
from src.data.dataset import BrainsetsDataset
from src.data.io import require_compute
from src.data.recording import Recording


def spike_count_series(recording, units, intervals, bin_size):
    """Count full, half-open bins within each interval, without bridging gaps."""
    edges = [start + np.arange(int(np.floor((stop-start)/bin_size))+1)*bin_size
             for start, stop in intervals if stop-start >= bin_size]
    if sum(len(edge)-1 for edge in edges) < 3:
        raise ValueError('At least three complete time bins are required')
    counts = []
    for row in units.itertuples():
        stored = recording.units.iloc[int(row.source_unit_row)]
        if str(stored.id) != str(row.id):
            raise ValueError('Neuron identity differs from the saved embedding metadata')
        spikes = recording.spikes(int(row.source_unit_row))
        if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
            raise ValueError('Invalid spike timestamps')
        counts.append(np.concatenate([np.diff(np.searchsorted(spikes, edge, side='left')) for edge in edges]))
    return np.asarray(counts, dtype=np.float64)


def anchor_rank_agreement(distances, correlations):
    """Spearman(distance, Pearson firing r) over matching nonself peers; ties get average ranks."""
    if distances.shape != correlations.shape or distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError('Expected matching square pair matrices')
    rows = []
    for anchor in range(len(distances)):
        valid = np.isfinite(distances[anchor]) & np.isfinite(correlations[anchor])
        valid[anchor] = False
        distance, correlation = distances[anchor, valid], correlations[anchor, valid]
        status = 'ok'
        if valid.sum() < 3:
            status = 'fewer_than_three_peers'
        elif np.ptp(distance) == 0 or np.ptp(correlation) == 0:
            status = 'constant_peer_values'
        rho = float(spearmanr(distance, correlation).statistic) if status == 'ok' else np.nan
        rows.append(dict(spearman_rho=rho, valid_peers=int(valid.sum()), status=status))
    return pd.DataFrame(rows)


def rank_stability(scores, epochs):
    """Compare neuron score rankings after aligning neuron identities across epochs."""
    wide = scores.pivot(index=['recording_id', 'source_unit_row'], columns='epoch', values='spearman_rho')
    wide = wide.reindex(columns=epochs).dropna()
    if len(wide) < 3:
        raise ValueError('Fewer than three neurons have valid scores at every epoch')
    return wide, wide.corr(method='spearman')


def plot(scores, wide, stability, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    epochs = list(cfg.epochs)
    rates = scores.loc[scores.status.eq('ok'), 'behavior_rate_hz']
    if not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError('Logarithmic firing-rate colors require finite positive rates')
    norm = LogNorm(rates.min(), rates.max())
    fig, axes = plt.subplots((len(epochs)+3)//3, 3, figsize=(18, 10), squeeze=False)
    for ax, epoch in zip(axes.flat, epochs):
        ordered = scores.loc[scores.epoch.eq(epoch) & scores.status.eq('ok')].sort_values('spearman_rho', ascending=False)
        ax.plot(np.arange(1, len(ordered)+1), ordered.spearman_rho, color='#85919B', lw=.8, zorder=1)
        ax.scatter(np.arange(1, len(ordered)+1), ordered.spearman_rho,
                   c=ordered.behavior_rate_hz, norm=norm, cmap='viridis', s=12, linewidths=0, zorder=2)
        ax.axhline(0, color='#67717C', ls='--', lw=.8)
        ax.set(title=f'Epoch {epoch} · median ρ = {ordered.spearman_rho.median():.3f}',
               xlabel='Neuron rank (highest ρ → lowest ρ)', ylabel='Spearman ρ: cosine distance vs firing r', ylim=(-1.05, 1.05))
        ax.spines[['top', 'right']].set_visible(False)
    for ax in list(axes.flat)[len(epochs):]:
        ax.axis('off')
    legend_ax = axes.flat[len(epochs)]
    color_ax = legend_ax.inset_axes([.08, .50, .78, .09])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), cax=color_ax, orientation='horizontal')
    ticks = [value for value in [1, 2, 5, 10, 20, 50, 100] if rates.min() <= value <= rates.max()]
    bar.set_ticks(ticks, labels=[str(value) for value in ticks])
    bar.minorticks_off()
    bar.set_label('Mean firing rate (Hz; logarithmic scale)', fontsize=12)
    legend_ax.text(.08, .77, 'Dot color: anchor neuron firing rate', fontsize=13, weight='bold', transform=legend_ax.transAxes)
    legend_ax.text(.08, .25, 'Same color scale at every epoch.\nMean over the behavior bins used for firing\ncorrelations, including silent bins.',
                   fontsize=11, transform=legend_ax.transAxes, linespacing=1.5, va='top')
    fig.suptitle('Per-neuron agreement: embedding distance versus firing correlation', fontsize=21, y=.98)
    fig.text(.5, .935, f'CP/ACB · original 128D neuron embeddings · Pearson firing correlation in {cfg.bin_size_s:g}s bins',
             ha='center', fontsize=12)
    fig.text(.045, .025, 'Each anchor is compared with every other selected neuron in its own recording; self-pairs excluded. '
             'Negative ρ means closer embeddings have more correlated firing.\n'
             'Neurons are sorted independently in each panel; horizontal positions do not identify the same neuron across panels. '
             'The four-neuron recording has only three peers per anchor.', fontsize=10, color='#526171')
    fig.subplots_adjust(left=.055, right=.98, top=.87, bottom=.14, wspace=.30, hspace=.35)
    fig.savefig(output/'sorted_neuron_spearman_firing_rate.png', dpi=180, facecolor='white')
    plt.close(fig)

    ordered = wide.sort_values(epochs[-1], ascending=False)
    fig, (ax, matrix_ax) = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw={'width_ratios': [2.2, 1]})
    values = ax.imshow(ordered.to_numpy().T, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1,
                       interpolation='nearest', extent=[.5, len(ordered)+.5, len(epochs)-.5, -.5])
    ax.set(yticks=np.arange(len(epochs)), yticklabels=[f'Epoch {e}' for e in epochs],
           xlabel=f'Same neurons throughout, sorted by epoch-{epochs[-1]} ρ (high → low)',
           title='Does each neuron retain its score?')
    fig.colorbar(values, ax=ax, fraction=.025, pad=.02, label='Per-neuron Spearman ρ')
    matrix = matrix_ax.imshow(stability, cmap='RdBu_r', vmin=-1, vmax=1)
    matrix_ax.set(xticks=np.arange(len(epochs)), xticklabels=epochs, yticks=np.arange(len(epochs)),
                  yticklabels=epochs, xlabel='Epoch', ylabel='Epoch', title='Stability of neuron ranking')
    for i in range(len(epochs)):
        for j in range(len(epochs)):
            value = stability.iloc[i, j]
            matrix_ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                           color='white' if abs(value) > .65 else 'black', fontsize=12)
    fig.colorbar(matrix, ax=matrix_ax, fraction=.045, pad=.03, label='Spearman between neuron-score rankings')
    fig.suptitle(f'Ranking stability across training · {len(wide):,} matched neurons', fontsize=21, y=.98)
    fig.text(.055, .035, 'Firing correlations and peer sets stay fixed; only the NuCLR embedding changes. '
             'Matrix: +1 = identical ranking, 0 = no monotonic agreement, −1 = reversed ranking.\n'
             'Descriptive training-cohort comparison. Scores depend on the number of peers and shared recording conditions.',
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.065, right=.95, top=.83, bottom=.20, wspace=.30)
    fig.savefig(output/'neuron_ranking_stability.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg):
    require_compute()
    run_dir, output = Path(cfg.run_dir), Path(cfg.output)
    epochs = list(map(int, cfg.epochs))
    dt = float(cfg.bin_size_s)
    if not np.isfinite(dt) or dt <= 0 or len(epochs) < 2 or epochs != sorted(set(epochs)):
        raise ValueError('Use a positive bin size and at least two increasing unique epochs')
    saved = load_checkpoint(run_dir/'ckpt'/f'epoch_{epochs[-1]:04d}.pt')
    data_cfg = OmegaConf.create(saved['config']['data'])
    dataset = BrainsetsDataset(data_cfg, saved['config'].get('cohort'))
    if dataset.fingerprint != saved['data_fingerprint']:
        raise ValueError('Current data or selection differs from the checkpoint')
    frames, embeddings = {}, {}
    for epoch in epochs:
        folder = run_dir/'identity_analysis' if epoch == 10 else run_dir/'epoch_umaps'/f'epoch_{epoch:04d}'
        frame = pd.read_csv(folder/'unit_metadata.csv', dtype={'animal': str})
        if frame.duplicated(['recording_id', 'source_unit_row']).any():
            raise ValueError('Duplicate neuron identities')
        with np.load(folder/'neuron_embeddings.npz') as arrays:
            values = arrays['trained'].astype(np.float64)
        if len(values) != len(frame) or not np.isfinite(values).all() or not (np.linalg.norm(values, axis=1) > 0).all():
            raise ValueError('Invalid embedding rows')
        keep = frame.included_in_analysis.to_numpy(bool)
        frames[epoch] = frame.loc[keep].reset_index(drop=True)
        embeddings[epoch] = values[keep]
        pd.testing.assert_frame_equal(frames[epochs[0]], frames[epoch])
    frame = frames[epochs[0]]
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output/'config.yaml', resolve=True)
    results, coverage = [], []
    manifest = dataset.manifest.set_index('id')
    for recording_id, group in frame.groupby('recording_id', sort=False):
        with Recording(manifest.loc[recording_id, 'source']) as recording:
            intervals = recording.intervals(data_cfg.domain, float(data_cfg.buffer_s))
            counts = spike_count_series(recording, group, intervals, dt)
        variable = counts.std(axis=1) > 0
        correlations = np.full((len(group), len(group)), np.nan)
        if variable.sum() >= 2:
            correlations[np.ix_(variable, variable)] = np.corrcoef(counts[variable])
        for epoch in epochs:
            vectors = embeddings[epoch][group.index]
            vectors = vectors/np.linalg.norm(vectors, axis=1, keepdims=True)
            distances = np.clip(1-vectors@vectors.T, 0, 2)
            metrics = anchor_rank_agreement(distances, correlations)
            local = group.reset_index(drop=True).copy()
            local['epoch'] = epoch
            local['behavior_rate_hz'] = counts.mean(axis=1)/dt
            results.append(pd.concat([local, metrics], axis=1))
        coverage.append(dict(recording_id=recording_id, neurons=len(group), variable_neurons=int(variable.sum()),
                             time_bins=counts.shape[1], analyzed_duration_s=counts.shape[1]*dt))
        print(f'{recording_id}: {len(group)} neurons, {counts.shape[1]} time bins, {len(epochs)} epochs', flush=True)
    scores = pd.concat(results, ignore_index=True)
    scores['neuron_rank'] = scores.groupby('epoch').spearman_rho.rank(method='min', ascending=False)
    scores.sort_values(['epoch', 'spearman_rho'], ascending=[True, False]).to_csv(output/'neuron_spearman_scores.csv', index=False)
    pd.DataFrame(coverage).to_csv(output/'recording_coverage.csv', index=False)
    wide, stability = rank_stability(scores, epochs)
    stability.to_csv(output/'ranking_stability.csv')
    recording_stability = []
    for recording_id, group in scores.groupby('recording_id'):
        _, matrix = rank_stability(group, epochs)
        for a, b in [(epochs[0], epochs[-1]), *zip(epochs[:-1], epochs[1:])]:
            recording_stability.append(dict(recording_id=recording_id, epoch_a=a, epoch_b=b, rho=matrix.loc[a, b]))
    pd.DataFrame(recording_stability).to_csv(output/'ranking_stability_by_recording.csv', index=False)
    summary = scores.groupby('epoch').spearman_rho.agg(['count', 'mean', 'median', 'min', 'max'])
    summary['negative_fraction'] = scores.groupby('epoch').spearman_rho.apply(lambda x: (x.dropna() < 0).mean())
    summary.to_csv(output/'summary_by_epoch.csv')
    plot(scores, wide, stability, cfg, output)
    print(summary.to_string(), flush=True)
    print('Neuron ranking stability:\n'+stability.to_string(), flush=True)
    print(f'Completed: {output}', flush=True)
