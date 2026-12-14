"""Time-weighted trial/ITI firing contrasts, distributions, and sorted bout maps.

Inside = all recorded cue-to-trial-end intervals, including nonresponses.
Outside = their complement in the behavior recording, including pre-cue delays.
The score is (inside Hz - outside Hz)/(inside Hz + outside Hz). Units silent
throughout behavior have an undefined score and are left unranked.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect, merge, subtract
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.experiments.tuning.bout_duration_ranked_heatmaps import group_profiles, shared_zscore


COLORS = {'D1': '#7b3294', 'D2': '#008837', 'CP': '#4c78a8', 'ACB': '#d18a16'}


def trial_partition(trials, behavior, start_column, end_column):
    bounds = trials[[start_column, end_column]].to_numpy(float)
    inside = merge(bounds)
    covered = intersect(inside, behavior)
    if not np.isclose(np.diff(inside).sum(), np.diff(covered).sum(), atol=1e-7, rtol=0):
        raise ValueError('Trial windows extend beyond observed behavior')
    outside = subtract(behavior, inside)
    seconds = np.array([np.diff(inside).sum(), np.diff(outside).sum()])
    if np.any(seconds <= 0):
        raise ValueError('Both inside and outside trial time must be observed')
    np.testing.assert_allclose(seconds.sum(), np.diff(merge(behavior)).sum(), atol=1e-7, rtol=0)
    return inside, outside, seconds


def firing_contrast(spikes, inside, outside, seconds):
    counts = np.array([np.diff(np.searchsorted(spikes, intervals, side='left'), axis=1).sum()
                       for intervals in (inside, outside)], dtype=np.int64)
    rates = counts/seconds
    score = (rates[0]-rates[1])/rates.sum() if rates.sum() > 0 else np.nan
    return counts, rates, score


def draw_distributions(units, cfg, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, layout='constrained')
    labeled = units.loc[units.label.isin(['D1', 'D2'])]
    panels = [
        (axes[0, 0], labeled, 'label', ['D1', 'D2'], 'D1 versus D2 · CP + ACB'),
        (axes[0, 1], units, 'region', ['CP', 'ACB'], 'CP versus ACB · all labels'),
        (axes[1, 0], labeled.loc[labeled.region.eq('CP')], 'label', ['D1', 'D2'], 'CP'),
        (axes[1, 1], labeled.loc[labeled.region.eq('ACB')], 'label', ['D1', 'D2'], 'ACB'),
    ]
    bins = np.linspace(-1, 1, round(2/float(cfg.histogram_bin_width))+1)
    for ax, frame, column, groups, title in panels:
        for group in groups:
            values = frame.loc[frame[column].eq(group), 'scaled_fr_change'].dropna()
            ax.hist(values, bins=bins, histtype='stepfilled', color=COLORS[group], alpha=.13)
            ax.hist(values, bins=bins, histtype='step', color=COLORS[group], linewidth=2,
                    label=f'{group} (n={len(values)})')
        ax.axvline(0, color='#333333', linestyle='--', lw=1)
        ax.set(title=title, xlim=(-1, 1), ylabel='Frequency (number of units)')
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e5e7eb')
        ax.legend(frameon=False)
    for ax in axes[1]:
        ax.set_xlabel('Scaled firing-rate change: inside vs outside trials')
    fig.suptitle('Trial firing-rate change · SUA + MUA', fontsize=17)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_ranked_maps(session, units, z, support, edges, cfg, path):
    n = len(units)
    fig, axes = plt.subplots(4, 3, figsize=(14, 13), sharex=True, sharey=True, layout='constrained')
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#e4e4e4')
    for row, condition in enumerate(['Left · reward', 'Right · reward', 'Left · omission', 'Right · omission']):
        for col, duration in enumerate(['Short', 'Middle', 'Long']):
            ax = axes[row, col]
            meta = support.loc[support.condition_index.eq(row) & support.duration_group.eq(col)].iloc[0]
            im = ax.imshow(z[row, col], origin='upper', aspect='auto', interpolation='nearest',
                           extent=[edges[0], edges[-1], n+.5, .5], cmap=cmap,
                           vmin=-float(cfg.zscore_limit), vmax=float(cfg.zscore_limit))
            ax.axvline(0, color='#111111', lw=1, ls='--')
            if np.isfinite(meta.median_duration_s):
                ax.axvline(meta.median_duration_s, color='#444444', lw=1, ls=':')
            ax.set_title(f'{duration} · n={meta.trials} · median {meta.median_duration_s:.2f} s', fontsize=10)
            if not meta.plotted:
                ax.text(.5, .5, 'Insufficient trials', ha='center', va='center', transform=ax.transAxes)
            if col == 0:
                ax.set_ylabel(condition+'\nUnit rank', fontsize=11)
            if row == 3:
                ax.set_xlabel('Time from bout onset (s)')
            ax.set_yticks(np.unique([1, max(1, round(n/2)), n]))
    sua = int(units.sorting.eq('sua').sum())
    mua = int(units.sorting.eq('mua').sum())
    fig.suptitle(f'{session} · {sua} SUA + {mua} MUA\n'
                 'Ranked by trial firing change: largest increase → largest decrease', fontsize=15)
    fig.colorbar(im, ax=axes, shrink=.65, pad=.02, extend='both',
                 label='Firing rate z-score (shared across panels per unit)')
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    inventory = pd.read_csv(source/'recordings.csv')
    bouts = pd.read_csv(source/'trial_bouts.csv')
    start, stop = map(float, cfg.window_s)
    width = float(cfg.bin_size_s)
    if width <= 0 or not start < 0 < stop or not np.isclose((stop-start)/width, round((stop-start)/width)):
        raise ValueError('Invalid time bins')
    edges = np.linspace(start, stop, round((stop-start)/width)+1)
    output.mkdir(parents=True, exist_ok=True)
    heatmaps = output/'session_heatmaps'
    heatmaps.mkdir(exist_ok=True)
    OmegaConf.save(cfg, output/'config.yaml')
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    all_units, sessions, panels = [], [], []
    for rec in inventory.itertuples():
        with Recording(rec.source) as recording:
            if recording.identity != rec.source_identity:
                raise ValueError(f'Source identity changed: {rec.session}')
            _, units = selected_units(recording, cfg.regions, cfg.sorting)
            if cfg.require_default_qc:
                units = units.loc[units.default_qc.eq(True).fillna(False)]
            units = units.reset_index(drop=True)
            behavior = recording.intervals('behavior')
            if recording.opto_start is not None and behavior[-1, 1] > recording.opto_start:
                raise ValueError('Behavior overlaps optotagging')
            inside, outside, seconds = trial_partition(recording.trials, behavior, cfg.trial_start, cfg.trial_end)
            trial_count = len(recording.trials)
            events = bouts.loc[bouts.session.eq(rec.session) & bouts.status.eq('included') &
                               bouts.neural_eligible.eq(True)].reset_index(drop=True)
            absolute_edges = events.onset_s.to_numpy()[:, None]+edges+float(recording.info['origin_s'])
            counts = np.empty((len(events), len(units), len(edges)-1), dtype=np.int32)
            rows = []
            for j, unit in enumerate(units.itertuples()):
                spikes = recording.spikes(int(unit.source_unit_row))
                if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
                    raise ValueError(f'Invalid spikes for {unit.global_unit_id}')
                spike_counts, rates, score = firing_contrast(spikes, inside, outside, seconds)
                observed = np.diff(np.searchsorted(spikes, behavior, side='left'), axis=1).sum()
                if spike_counts.sum() != observed:
                    raise ValueError('Inside/outside spike counts do not partition behavior')
                counts[:, j] = np.diff(np.searchsorted(spikes, absolute_edges, side='left'), axis=1)
                rows.append(dict(session=rec.session, unit_id=unit.id, global_unit_id=unit.global_unit_id,
                                 source_unit_row=unit.source_unit_row, label=unit.label,
                                 region=unit.ccf_acronym, sorting=unit.decoder_label,
                                 default_qc=unit.default_qc, inside_seconds=seconds[0], outside_seconds=seconds[1],
                                 inside_spikes=spike_counts[0], outside_spikes=spike_counts[1],
                                 inside_hz=rates[0], outside_hz=rates[1], scaled_fr_change=score,
                                 status='ranked' if np.isfinite(score) else 'silent_during_behavior',
                                 profile_column=j))
        metrics = pd.DataFrame(rows).sort_values(['scaled_fr_change', 'unit_id'], ascending=[False, True])
        ranked = metrics.loc[metrics.status.eq('ranked')].copy()
        metrics['rank'] = pd.Series(np.arange(1, len(ranked)+1), index=ranked.index, dtype='Int64')
        ranked = metrics.loc[ranked.index]
        profiles, support = group_profiles(counts, events, edges, int(cfg.minimum_panel_trials))
        profiles = profiles[:, :, ranked.profile_column.to_numpy(), :]
        z = shared_zscore(profiles)
        slug = rec.session.replace(' · ', '_')
        path = heatmaps/f'{slug}.png'
        draw_ranked_maps(rec.session, ranked, z, support, edges, cfg, path)
        all_units.append(metrics.drop(columns='profile_column'))
        support['session'] = rec.session
        panels.append(support)
        sessions.append(dict(session=rec.session, trials=trial_count,
                             inside_seconds=seconds[0], outside_seconds=seconds[1],
                             sua_units=int(metrics.sorting.eq('sua').sum()),
                             mua_units=int(metrics.sorting.eq('mua').sum()), ranked_units=len(ranked),
                             unranked_units=len(metrics)-len(ranked), figure=str(path)))
        print(f'{rec.session}: {len(ranked)} ranked units; inside {seconds[0]:.1f} s, outside {seconds[1]:.1f} s', flush=True)
    units = pd.concat(all_units, ignore_index=True)
    units.to_csv(output/'unit_trial_firing_change.csv', index=False)
    pd.DataFrame(sessions).to_csv(output/'session_summary.csv', index=False)
    pd.concat(panels, ignore_index=True).to_csv(output/'panel_trial_counts.csv', index=False)
    draw_distributions(units, cfg, output/'trial_firing_change_distributions.png')
    labeled = units.loc[units.label.isin(['D1', 'D2'])]
    print(labeled.groupby(['label', 'region']).scaled_fr_change.agg(['count', 'median']).round(3).to_string())
    print(f'Saved {output}', flush=True)
