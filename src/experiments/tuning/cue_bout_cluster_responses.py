"""Spike-derived peri-bout time courses for the existing two-interval trial clusters."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.cue_bout_trial_clusters import CLUSTER_COLORS, OUTCOMES


def run(cfg):
    output, source = resolve(cfg.output), resolve(cfg.source)
    source_cfg = OmegaConf.load(source/'config.yaml')
    units = pd.read_csv(output/'selected_neurons.csv').sort_values('row_rank')
    membership = pd.read_csv(output/'trial_clusters.csv')
    membership = membership.loc[membership.status.eq('clustered')].copy()
    start, stop = float(cfg.response_start_s), float(cfg.response_stop_s)
    dt, sigma = float(cfg.response_bin_s), float(cfg.response_smooth_sigma_s)
    if not np.isfinite([start, stop, dt, sigma]).all() or stop <= start or dt <= 0 or sigma < 0:
        raise ValueError('Invalid response window, bin width, or smoothing')
    n_bins = round((stop-start)/dt)
    if not np.isclose(n_bins*dt, stop-start):
        raise ValueError('Bin width must divide the response window')
    padding = int(np.ceil(4*sigma/dt))
    edges = start + np.arange(-padding, n_bins+padding+1)*dt
    times = start + (np.arange(n_bins)+.5)*dt
    fig, axes = plt.subplots(len(units), 2, figsize=(14, 3.2*len(units)+1.7),
                             sharex=True, squeeze=False)
    summaries, curves = [], []
    with Recording(source_cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        metadata = recording.units.set_index('id')
        bounds = recording.intervals('behavior')-origin
        for row, unit in enumerate(units.itertuples(index=False)):
            trials = membership.loc[membership.unit_id.eq(unit.unit_id)].copy()
            if trials.trial_index.duplicated().any():
                raise ValueError('Each trial must belong to one cluster per neuron')
            covered = np.zeros(len(trials), dtype=bool)
            for low, high in bounds:
                covered |= (trials.onset_s+edges[0] >= low) & (trials.onset_s+edges[-1] <= high)
            trials['response_covered'] = covered
            source_row = int(metadata.loc[unit.unit_id, 'source_unit_row'])
            spikes = recording.spikes(source_row)-origin
            if not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
                raise ValueError('Expected finite sorted spike timestamps')
            event_edges = trials.onset_s.to_numpy()[:, None]+edges
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=1)
            np.testing.assert_array_equal(counts.sum(axis=1),
                np.searchsorted(spikes, event_edges[:, -1], side='left')-
                np.searchsorted(spikes, event_edges[:, 0], side='left'))
            rates = counts/dt
            if sigma:
                rates = gaussian_filter1d(rates, sigma/dt, axis=1)
            rates = rates[:, padding:padding+n_bins]
            row_maximum = 0.
            for col, outcome in enumerate(OUTCOMES):
                ax = axes[row, col]
                group = trials.outcome.eq(outcome).to_numpy()
                clusters = sorted(trials.loc[group, 'cluster'].unique())
                for cluster in clusters:
                    assigned = group & trials.cluster.eq(cluster).to_numpy()
                    selected = assigned & covered
                    n = int(selected.sum())
                    if not n:
                        raise ValueError(f'No covered responses for neuron {unit.unit_id}, {outcome}, C{cluster}')
                    mean = rates[selected].mean(axis=0)
                    sem = rates[selected].std(axis=0, ddof=1)/np.sqrt(n) if n > 1 else np.zeros(n_bins)
                    color = CLUSTER_COLORS[int(cluster)-1]
                    ax.plot(times, mean, color=color, lw=1.8, label=f'C{cluster} (n={n})')
                    ax.fill_between(times, np.maximum(0, mean-sem), mean+sem, color=color, alpha=.2)
                    row_maximum = max(row_maximum, float((mean+sem).max()))
                    included = trials.loc[selected]
                    cue = float((included.cue_s-included.onset_s).median())
                    offset = float((included.offset_s-included.onset_s).median())
                    # Event markers use axes-relative heights so they do not alter rate limits.
                    height = .96-.06*(int(cluster)-1)
                    ax.plot(cue, height, marker='v', color=color, ms=5, transform=ax.get_xaxis_transform())
                    ax.plot(offset, height, marker='s', color=color, ms=4, transform=ax.get_xaxis_transform())
                    summaries.append(dict(unit_id=unit.unit_id, outcome=outcome, cluster=cluster,
                        assigned_trials=int(assigned.sum()), plotted_trials=n,
                        median_cue_relative_s=cue, median_offset_relative_s=offset))
                    curves.append(pd.DataFrame(dict(unit_id=unit.unit_id, outcome=outcome,
                        cluster=cluster, trials=n, time_from_onset_s=times, mean_rate_hz=mean, sem_rate_hz=sem)))
                ax.axvline(0, color='#555555', ls='--', lw=1)
                ax.set_title(f'Neuron {unit.unit_id} · {unit.region} · {unit.cell_type} — {outcome.upper()}',
                             fontsize=12, loc='left')
                ax.set_xlim(start, stop)
                ax.set_ylabel('Firing rate (Hz)')
                ax.spines[['top', 'right']].set_visible(False)
                ax.grid(axis='y', alpha=.15)
                ax.legend(loc='upper right', fontsize=9, frameon=False, ncol=min(len(clusters), 3))
            for ax in axes[row]:
                ax.set_ylim(0, max(1., row_maximum*1.18))
    fig.suptitle('Actual firing-rate responses of the trial clusters', fontsize=23, y=.98)
    fig.text(.51, .949, f'Aligned to lick-bout onset · {dt*1000:g}-ms bins · '
             f'{sigma*1000:g}-ms Gaussian σ · Mean ± SEM across individual trials', ha='center', fontsize=12)
    fig.text(.51, .924, 'Existing cluster assignments retained · Same firing-rate scale within each neuron',
             ha='center', fontsize=11)
    fig.supxlabel('Time from lick-bout onset (s)', y=.045, fontsize=15)
    fig.text(.51, .018, 'Dashed line: bout onset · Colored ▼: cluster median cue · Colored ■: cluster median bout offset\n'
             'Curves use the trials that defined each cluster; differences are descriptive, not independent validation.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.075, right=.98, top=.89, bottom=.085, hspace=.40, wspace=.20)
    path = output/'cluster_response_shapes.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    pd.concat(curves, ignore_index=True).to_csv(output/'cluster_response_curves.csv', index=False)
    pd.DataFrame(summaries).to_csv(output/'cluster_response_support.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    print(f'Saved {path}', flush=True)
    support = pd.DataFrame(summaries)
    print(f'{len(support)} cluster curves; '
          f'{(support.assigned_trials-support.plotted_trials).sum()} trial responses excluded for incomplete coverage.',
          flush=True)
