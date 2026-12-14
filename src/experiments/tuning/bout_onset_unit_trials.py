"""Single-trial bout-aligned responses, retaining within-condition chronology."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def plot_trials(output, trials, rates, edges, cfg, title, stem, rolling=False,
                rate_label='Firing rate (spikes/s)'):
    """Use identical trial rows and a pooled color scale in all four panels."""
    panels = []
    for condition in CONDITIONS:
        selected = trials.condition.eq(condition).to_numpy()
        values = rates[selected]
        if rolling:
            values = pd.DataFrame(values).rolling(
                int(cfg.rolling_trials), center=True, min_periods=1).mean().to_numpy()
        panels.append((trials.loc[selected], values))
    cap = max(float(np.percentile(np.concatenate([p[1] for p in panels]),
                                  float(cfg.color_percentile))), 1.)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), sharex=True)
    for ax, condition, (rows, values) in zip(axes.ravel(), CONDITIONS, panels):
        n = len(rows)
        im = ax.imshow(values, origin='upper', aspect='auto', interpolation='nearest',
                       extent=[edges[0], edges[-1], n + .5, .5],
                       cmap='magma', vmin=0, vmax=cap)
        ticks = np.unique(np.round(np.linspace(0, n - 1, 5)).astype(int))
        ax.set(yticks=ticks + 1, yticklabels=ticks + 1,
               ylabel='Trial within condition (earliest at top)',
               xlabel='Time from first post-cue lick-bout onset (s)',
               title=f'{condition.replace("_", " · ").upper()} · {n} trials',
               xlim=(edges[0], edges[-1]))
        ax.axvline(0, color='#58d5db', lw=1, ls='--')
        ax.tick_params(axis='x', labelbottom=True)
        clock = ax.secondary_yaxis('right')
        clock.set_yticks(ticks + 1, [f'{t / 60:.1f}' for t in rows.onset_s.iloc[ticks]])
        clock.set_ylabel('Recording time (min)', fontsize=9)
        clock.tick_params(labelsize=9)
    smooth_ms = float(cfg.bin_size_s) * int(cfg.smooth_bins) * 1000
    description = (f'Centered {cfg.rolling_trials}-trial mean within each condition'
                   if rolling else 'Individual trials · no averaging across trials')
    fig.suptitle(f'{title}\n{description}', fontsize=17, y=.97)
    fig.subplots_adjust(left=.075, right=.84, top=.88, bottom=.16, wspace=.52, hspace=.37)
    fig.colorbar(im, cax=fig.add_axes([.925, .25, .015, .48]), label=rate_label, extend='max')
    footer = (f'First bout onset after cue; bout starts after >{cfg.bout_gap_s:g} s without either-spout licking. '
              f'{1000 * cfg.bin_size_s:g}-ms bins; {smooth_ms:g}-ms centered time smoothing.\n'
              'Same trials in every unit plot. Trial ranks are condition-specific; right axes show actual recording time. '
              'Dashed line: bout onset.\n'
              f'One Hz scale across all four panels, capped at pooled {cfg.color_percentile:g}th percentile '
              f'({cap:.1f} Hz); no row normalization. ')
    footer += ('Rolling windows overlap; fewer trials contribute at edges.' if rolling
               else 'Each row contains only that trial’s spikes or licks.')
    fig.text(.075, .035, footer, fontsize=9, linespacing=1.6)
    suffix = '_rolling' if rolling else ''
    fig.savefig(output / f'{stem}{suffix}.png', dpi=180)
    plt.close(fig)


def run(cfg):
    require_compute()
    output = Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing figures: {output}')
    dt, width = float(cfg.bin_size_s), int(cfg.smooth_bins)
    if dt <= 0 or width < 1 or width % 2 != 1 or int(cfg.rolling_trials) < 1:
        raise ValueError('Require positive bins, odd positive smoothing width and positive trial window')
    bins = round((float(cfg.before_s) + float(cfg.after_s)) / dt)
    if not np.isclose(bins * dt, cfg.before_s + cfg.after_s):
        raise ValueError('Display duration must be an integer number of bins')
    half = width // 2
    edges = np.arange(bins + 1) * dt - float(cfg.before_s)
    padded_edges = np.arange(-half, bins + half + 1) * dt - float(cfg.before_s)
    with Recording(cfg.recording) as rec:
        origin = float(rec.info['origin_s'])
        bounds = rec.intervals('behavior') - origin
        all_trials, _ = audit_trials(rec)
        all_trials = all_trials.sort_values('goCue_start_time').copy()
        all_trials['next_cue_s'] = all_trials.goCue_start_time.shift(-1).fillna(np.inf)
        eligible = all_trials.loc[all_trials.usable & all_trials.animal_response.isin([0, 1])]
        contacts = np.sort(np.r_[rec.events('left_lick'), rec.events('right_lick')]) - origin
        if not len(contacts):
            raise ValueError('No licking events')
        starts = np.flatnonzero(np.r_[True, np.diff(contacts) > cfg.bout_gap_s])
        ends = np.r_[starts[1:] - 1, len(contacts) - 1]
        onsets = contacts[starts]
        records = []
        for row in eligible.itertuples():
            j = np.searchsorted(onsets, row.goCue_start_time)
            record = dict(stored_trial_index=int(row.stored_trial_index),
                          cue_time_s=row.goCue_start_time,
                          condition=('left' if row.animal_response == 0 else 'right')
                          + ('_reward' if row.rewarded == 1 else '_omission'),
                          status='no_postcue_bout')
            if j < len(onsets) and onsets[j] < row.stop_time:
                onset = onsets[j]
                covered = any(onset + min(padded_edges[0], -float(cfg.bout_gap_s)) >= a
                              and onset + padded_edges[-1] <= b for a, b in bounds)
                status = ('included' if covered else 'incomplete_behavior_window')
                if onset + padded_edges[-1] >= row.next_cue_s:
                    status = 'window_reaches_next_cue'
                record.update(onset_s=onset, latency_s=onset - row.goCue_start_time,
                              bout_duration_s=contacts[ends[j]] - onset,
                              bout_licks=int(ends[j] - starts[j] + 1), status=status)
            records.append(record)
        audit = pd.DataFrame(records)
        trials = audit.loc[audit.status.eq('included')].reset_index(drop=True)
        trials['condition_trial'] = trials.groupby('condition').cumcount() + 1
        if set(trials.condition) != set(CONDITIONS):
            raise ValueError('Every choice/outcome condition must have retained trials')
        assert trials.stored_trial_index.is_unique and trials.onset_s.is_monotonic_increasing
        selected = []
        for unit_id in cfg.unit_ids:
            found = rec.units.loc[rec.units.id.astype(str).eq(str(unit_id))]
            if len(found) != 1:
                raise ValueError(f'Expected exactly one unit with ID {unit_id}')
            selected.append(found.iloc[0])
        units = pd.DataFrame(selected).reset_index(drop=True)
        absolute_edges = trials.onset_s.to_numpy()[:, None] + padded_edges
        counts = []
        for unit in units.itertuples():
            spikes = rec.spikes(int(unit.source_unit_row)) - origin
            if np.any(np.diff(spikes) < 0):
                raise ValueError(f'Unsorted spikes for unit {unit.id}')
            binned = np.diff(np.searchsorted(spikes, absolute_edges, side='left'), axis=1)
            # Check every row independently, including exact half-open endpoints.
            for i, row_edges in enumerate(absolute_edges):
                local = spikes[(spikes >= row_edges[0]) & (spikes < row_edges[-1])]
                np.testing.assert_array_equal(binned[i], np.histogram(local, row_edges)[0])
            counts.append(binned)
        counts = np.stack(counts)
        lick_counts = np.diff(np.searchsorted(contacts, absolute_edges, side='left'), axis=1)
        source_path = str(rec.path)
    rates = np.lib.stride_tricks.sliding_window_view(counts, width, axis=-1).mean(-1) / dt
    lick_rates = np.lib.stride_tricks.sliding_window_view(lick_counts, width, axis=-1).mean(-1) / dt
    assert rates.shape == (len(units), len(trials), bins) and np.isfinite(rates).all()
    (output / 'cache').mkdir(parents=True)
    audit.to_csv(output / 'trial_selection.csv', index=False)
    trials.to_csv(output / 'displayed_trials.csv', index=False)
    units[['id', 'source_unit_row', 'ccf_acronym', 'decoder_label', 'label']].to_csv(
        output / 'units.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings['source_path'] = source_path
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    np.savez_compressed(output / 'cache/trial_counts.npz', spike_counts=counts,
                        lick_counts=lick_counts, padded_edges_s=padded_edges,
                        edges_s=edges, unit_ids=units.id.to_numpy(),
                        stored_trial_index=trials.stored_trial_index.to_numpy())
    for i, unit in enumerate(units.itertuples()):
        title = (f'December 10 · {unit.ccf_acronym} unit {unit.id} · '
                 f'{unit.decoder_label.upper()} · {unit.label}')
        for rolling in [False, True]:
            plot_trials(output, trials, rates[i], edges, cfg, title,
                        f'unit_{unit.id}_bout_onset_trials', rolling)
    plot_trials(output, trials, lick_rates, edges, cfg, 'December 10 · licking, both spouts',
                'licking_bout_onset_trials', rolling=True, rate_label='Lick rate (licks/s)')
    print(audit.status.value_counts().to_string())
    print(trials.groupby('condition').agg(trials=('onset_s', 'size'),
          first_onset_s=('onset_s', 'min'), last_onset_s=('onset_s', 'max')).to_string())
    print(f'Saved {2 * len(units) + 1} figures to {output}', flush=True)
