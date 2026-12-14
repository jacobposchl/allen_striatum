"""Exact cue-aligned single-unit trial rates using population-PSTH eligibility."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import audit_trials, recording_path
from src.experiments.responses.population_psth import read_units


def run(cfg, unit_id, output):
    require_compute()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with Recording(recording_path(cfg)) as recording:
        trials, info = audit_trials(recording, allow_no_opto=bool(cfg.get('allow_no_opto', False)))
        _, units = read_units(recording, cfg)
        selected = units.loc[units.id.astype(str).eq(str(unit_id))].copy()
        if len(selected) != 1:
            raise ValueError(f'Expected exactly one included unit with ID {unit_id}')
        unit = selected.iloc[0]
        trials = trials.loc[
            trials.usable.eq(True) & np.isfinite(trials.goCue_start_time)
            & (trials.goCue_start_time - cfg.before_s >= trials.start_time)
            & (trials.goCue_start_time + cfg.after_s <= trials.stop_time)
            & (trials.goCue_start_time - cfg.before_s >= 0)
            & (trials.goCue_start_time + cfg.after_s <= float(info['opto_start_s']))
        ].sort_values('goCue_start_time').reset_index(drop=True)
        if not len(trials):
            raise ValueError('No trials contain the full display interval')
        dt = float(cfg.bin_size_s)
        bins = round((cfg.before_s + cfg.after_s) / dt)
        edges = -float(cfg.before_s) + np.arange(bins + 1) * dt
        centers = (edges[:-1] + edges[1:]) / 2
        origin = float(info['clock']['origin_s'])
        absolute_edges = trials.goCue_start_time.to_numpy()[:, None] + origin + edges
        spikes = recording.spikes(int(unit.source_unit_row))
        counts = np.diff(np.searchsorted(spikes, absolute_edges, side='left'), axis=1)
        if counts.min() < 0 or not np.all(np.diff(spikes) >= 0):
            raise ValueError('Spike timestamps are not sorted')
        identity = recording.identity
    rate = counts / dt
    trials.insert(0, 'display_trial', np.arange(1, len(trials) + 1))
    intervals = {'precue': (-1., -.2), 'early_postcue': (.05, .45), 'recovery': (.6, 1.4)}
    for name, (start, stop) in intervals.items():
        trials[name + '_rate_hz'] = rate[:, (centers >= start) & (centers < stop)].mean(axis=1)
    output.mkdir(parents=True)
    (output / 'cache').mkdir()
    selected.to_csv(output / 'unit.csv', index=False)
    trials.to_csv(output / 'trials.csv', index=False)
    pd.DataFrame({'time_from_cue_s': centers, 'mean_rate_hz': rate.mean(0),
                  'sem_rate_hz': rate.std(0, ddof=1) / np.sqrt(len(trials))}).to_csv(output / 'mean_response.csv', index=False)
    np.savez_compressed(output / 'cache/trial_counts.npz', counts=counts, edges_s=edges,
                        source_trial_index=trials.stored_trial_index.to_numpy())
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(output=str(output), unit_id=str(unit_id), source_identity=identity,
                    source_unit_row=int(unit.source_unit_row), trials=len(trials),
                    method='Same complete-window eligibility and exact half-open spike bins as population_psth; no temporal smoothing. All retained trials in chronological order, including no-response trials.',
                    color='Single-trial firing rate in Hz; linear colors saturate at the 99th percentile of this unit\'s trial-bin rates. Exact counts saved separately.',
                    label='Recorded predicted_cell_type annotation, not inferred from neighboring figure rows.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    plot(output, unit, trials, rate, edges, cfg)
    print(f'Unit {unit_id}: {unit.region}, {unit.decoder_label}, {unit.label}; {len(trials)} trials')
    print(trials[[name + '_rate_hz' for name in intervals]].mean().to_string())
    print(f'Saved {output / "trial_firing_rate.png"}')


def plot(output, unit, trials, rates, edges, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    centers = (edges[:-1] + edges[1:]) / 2
    n = len(trials)
    mean = rates.mean(0)
    sem = rates.std(0, ddof=1) / np.sqrt(n)
    upper = max(float(np.quantile(rates, .99)), float(1 / cfg.bin_size_s))
    saturated = float((rates > upper).mean() * 100)
    fig = plt.figure(figsize=(11, 10.5))
    grid = fig.add_gridspec(3, 1, height_ratios=[1.35, 6.8, .18],
                           left=.12, right=.87, bottom=.14, top=.89, hspace=.32)
    average = fig.add_subplot(grid[0])
    heat = fig.add_subplot(grid[1], sharex=average)
    color = fig.add_subplot(grid[2])
    average.fill_between(centers, mean - sem, mean + sem, color='#b8c7d6', alpha=.8)
    average.plot(centers, mean, color='#263d52', lw=1.8)
    average.set(ylabel='Mean firing rate (Hz)', title='Mean across the same trials · shading = SEM')
    average.tick_params(labelbottom=False)
    im = heat.imshow(rates, aspect='auto', interpolation='nearest', cmap='magma',
                     vmin=0, vmax=upper, extent=[edges[0], edges[-1], n, 0])
    row_ticks = np.unique(np.r_[0, np.arange(99, n, 100), n - 1]).astype(int)
    heat.set(yticks=row_ticks + .5, yticklabels=row_ticks + 1,
             ylabel='Trial (chronological order)', xlabel='Time from go cue (s)')
    clock = heat.secondary_yaxis('right')
    clock.set_yticks(row_ticks + .5, [f'{trials.goCue_start_time.iloc[i] / 60:.1f}' for i in row_ticks])
    clock.set_ylabel('Recording time at cue (min)', labelpad=10)
    for ax in [average, heat]:
        ax.axvline(0, color='#8b9caf', ls='--', lw=1)
        ax.set_xlim(edges[0], edges[-1])
        ax.spines[['top', 'right']].set_visible(False)
    fig.colorbar(im, cax=color, orientation='horizontal', label='Single-trial firing rate (Hz)', extend='max')
    fig.suptitle(f'{cfg.animal} · {str(cfg.session)[:10]} · {unit.region} unit {unit.id}\n'
                 f'{"Single unit" if unit.decoder_label == "sua" else "Multi-unit"} · recorded label: {unit.label} · '
                 f'{n} trials · {1000 * cfg.bin_size_s:g} ms bins', fontsize=15, y=.965)
    fig.text(.12, .035, f'Each heatmap row is one trial; exact spike counts / {cfg.bin_size_s:g} s, without smoothing or trial averaging.\n'
             f'Color scale capped at {upper:g} Hz ({saturated:.2f}% of bins above the cap); all counts retained. '
             'Trials and time window match the population figure.', fontsize=9)
    fig.savefig(output / 'trial_firing_rate.png', dpi=200)
    plt.close(fig)
