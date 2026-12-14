"""Whole-recording spike-count rates with optional per-neuron z-scoring."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.recording import Recording


def run(cfg):
    width = float(cfg.bin_minutes) * 60
    if not np.isfinite(width) or width <= 0:
        raise ValueError('Bin duration must be positive and finite.')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    with Recording(cfg.source) as recording:
        spike_domain = recording._interval('spikes/domain')
        clock_known = recording.info.get('origin_s') is not None and recording.info.get('duration_s') is not None
        bounds = recording.intervals('full') if clock_known else spike_domain
        origin, stop = bounds[0, 0], bounds[-1, 1]
        edges = np.r_[np.arange(origin, stop, width), stop]
        units = recording.units
        selected = units.decoder_label.isin(list(cfg.sorting)).to_numpy()
        metadata = units.loc[selected, ['id', 'ccf_acronym', 'label', 'decoder_label']].reset_index(drop=True)
        if metadata.empty:
            raise ValueError('No units match the sorting selection.')
        counts = np.zeros((len(metadata), len(edges) - 1), dtype=np.int64)
        exposure = np.zeros(len(edges) - 1)
        print(f'Counting spikes for {len(metadata)} units in {len(exposure)} time bins.', flush=True)
        for column, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
            intervals = intersect(spike_domain, [[start, end]])
            exposure[column] = np.diff(intervals, axis=1).sum()
            counts[:, column] = recording.spike_counts(intervals)[selected]
        np.testing.assert_array_equal(counts.sum(1), recording.spike_counts(intersect(spike_domain, bounds))[selected])
        opto = recording.opto_start
    rates = np.divide(counts, exposure[None], out=np.full(counts.shape, np.nan), where=exposure[None] > 0)
    if not (exposure > 0).any():
        raise ValueError('No observed spike exposure in this recording.')
    metadata['mean_rate_hz'] = counts.sum(1) / exposure.sum()
    row_zscore = bool(cfg.get('row_zscore', False))
    if row_zscore and (exposure > 0).sum() < 2:
        raise ValueError('At least two observed time bins are required for row z-scoring.')
    displayed = rates.copy()
    if row_zscore:
        mean = np.nanmean(rates, axis=1, keepdims=True)
        sd = np.nanstd(rates, axis=1, keepdims=True)
        varying = sd[:, 0] > 1e-12
        displayed = np.divide(rates - mean, sd, out=np.zeros_like(rates), where=sd > 1e-12)
        displayed[~np.isfinite(rates)] = np.nan
        np.testing.assert_allclose(np.nanmean(displayed[varying], axis=1), 0, atol=1e-10)
        np.testing.assert_allclose(np.nanstd(displayed[varying], axis=1), 1, atol=1e-10)
        print(f'Row z-score across valid bins; {(~varying).sum()} constant rows displayed at zero.', flush=True)
    minutes = (edges - origin) / 60
    centers = .5 * (minutes[:-1] + minutes[1:])
    slopes = np.full(len(metadata), np.nan)
    raw_slopes = np.full(len(metadata), np.nan)
    for index in range(len(metadata)):
        valid = np.isfinite(displayed[index])
        if valid.sum() >= 2:
            time = centers[valid] - centers[valid].mean()
            slopes[index] = time @ displayed[index, valid] / (time @ time)
            raw_slopes[index] = time @ rates[index, valid] / (time @ time)
    metadata['firing_rate_slope_hz_per_min'] = raw_slopes
    metadata['displayed_rate_slope_per_min'] = slopes
    row_order = cfg.get('row_order', 'mean_rate')
    if row_order not in {'mean_rate', 'slope'}:
        raise ValueError('Row order must be mean_rate or slope.')
    score = slopes if row_order == 'slope' else metadata.mean_rate_hz.to_numpy()
    order = np.lexsort((metadata.id.to_numpy(), -np.nan_to_num(score, nan=-np.inf)))
    metadata = metadata.iloc[order].reset_index(drop=True)
    counts, rates, displayed = counts[order], rates[order], displayed[order]
    if row_order == 'slope':
        finite_slopes = metadata.displayed_rate_slope_per_min.dropna().to_numpy()
        if np.any(np.diff(finite_slopes) > 1e-12):
            raise ValueError('Slope ordering failed.')
    metadata['plot_row'] = np.arange(1, len(metadata) + 1)
    table = metadata.loc[metadata.index.repeat(len(exposure))].reset_index(drop=True)
    table['bin_start_min'] = np.tile(minutes[:-1], len(metadata))
    table['bin_end_min'] = np.tile(minutes[1:], len(metadata))
    table['exposure_s'] = np.tile(exposure, len(metadata))
    table['spike_count'] = counts.ravel()
    table['firing_rate_hz'] = rates.ravel()
    if row_zscore:
        table['firing_rate_row_zscore'] = displayed.ravel()
    table.to_csv(output / 'neuron_bin_firing_rates.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')

    fig, ax = plt.subplots(figsize=(12, 9))
    title_top = .80 if len(exposure) == 1 else (.83 if '\n' in cfg.session_label else .88)
    fig.subplots_adjust(left=.12, right=.87, bottom=.10, top=title_top)
    color = plt.get_cmap('RdBu_r' if row_zscore else 'viridis').copy()
    color.set_bad('#bdbdbd')
    limit = float(cfg.get('zscore_limit', max(1., np.ceil(np.nanmax(np.abs(displayed)))))) if row_zscore else np.nanmax(rates)
    im = ax.pcolormesh(minutes, np.arange(len(metadata) + 1) + .5, displayed,
                       cmap=color, vmin=-limit if row_zscore else 0, vmax=limit,
                       shading='flat', rasterized=True)
    ax.set_ylim(len(metadata) + .5, .5)
    time_label = 'Recording time (min)' if clock_known else 'Time since first recorded spike (min)'
    ax.set(xlim=(0, minutes[-1]), xlabel=time_label,
           ylabel=('Neuron rank · Increasing → decreasing firing rate' if row_order == 'slope'
                   else 'Neuron rank · Highest to lowest mean firing rate'))
    ticks = np.unique(np.r_[1, np.arange(50, len(metadata), 50), len(metadata)])
    ax.set_yticks(ticks)
    ax.set_xticks(np.arange(0, minutes[-1] + 1e-6, float(cfg.bin_minutes)))
    if opto is not None and origin < opto < stop:
        ax.axvline((opto - origin) / 60, color='white', ls='--', lw=1.5, label='Optotagging starts')
        ax.legend(loc='lower left', framealpha=.9, fontsize=10)
    bar = fig.colorbar(im, cax=fig.add_axes([.90, .15, .023, .65]))
    bar.set_label('Firing rate · Within-neuron z-score' if row_zscore else 'Firing rate (Hz)', fontsize=12)
    fig.suptitle(f'{cfg.session_label} · Firing rate across the recording', fontsize=18, y=.97)
    subtitle = f'{len(metadata)} SUA/MUA units · All regions · {cfg.bin_minutes:g}-minute bins'
    if len(exposure) == 1:
        subtitle += '\nOne partial bin: z-score and slope unavailable'
    ax.set_title(subtitle, fontsize=12, pad=13)
    filename = 'recording_firing_rates' + ('_row_zscore' if row_zscore else '')
    if row_order == 'slope':
        filename += '_slope_order'
    path = output / f'{filename}.png'
    fig.savefig(path, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(f'Duration {minutes[-1]:.3f} min; final exposure {exposure[-1]:.3f} s; max rate {np.nanmax(rates):.3f} Hz.', flush=True)
    print(path.resolve(), flush=True)
    return dict(metadata=metadata, displayed=displayed, minutes=minutes,
                opto_min=None if opto is None else (opto - origin) / 60, path=path,
                clock_known=clock_known, time_label=time_label)


def run_sessions(cfg):
    """Generate matching session figures and a shared-scale overview."""
    from datetime import date

    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    panels, summary = [], []
    for session in cfg.sessions:
        matches = sorted(Path(cfg.root).glob(f'*_{session}_*_experiment1_recording1.h5'))
        if len(matches) != 1:
            raise ValueError(f'Expected one main recording for {session}, found {len(matches)}.')
        day = date.fromisoformat(str(session))
        label = f'{day.strftime("%B")} {day.day}, {day.year}'
        settings = OmegaConf.create(dict(source=str(matches[0]), output=str(output / str(session)),
            session_label=label, bin_minutes=cfg.bin_minutes, sorting=list(cfg.sorting),
            row_zscore=True, row_order='slope', zscore_limit=cfg.zscore_limit, dpi=cfg.dpi))
        result = run(settings)
        result['label'] = label
        panels.append(result)
        summary.append(dict(session=session, units=len(result['metadata']),
                            duration_min=result['minutes'][-1], bins=result['displayed'].shape[1],
                            optotagging_start_min=result['opto_min'], figure=str(result['path'])))
    pd.DataFrame(summary).to_csv(output / 'session_summary.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    plot_overview(panels, cfg, output / 'all_sessions_five_minute_firing_rates.png')


def plot_overview(panels, cfg, path):
    rows = int(np.ceil(len(panels) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(14, rows * 3.7), squeeze=False)
    fig.subplots_adjust(left=.07, right=.88, bottom=.07, top=.85 if rows >= 3 else .80,
                        wspace=.23, hspace=.45)
    max_minutes = np.ceil(max(p['minutes'][-1] for p in panels) / 10) * 10
    for ax, result in zip(axes.flat, panels):
        n = len(result['metadata'])
        im = ax.pcolormesh(result['minutes'], np.arange(n + 1) + .5, result['displayed'],
                           cmap='RdBu_r', vmin=-cfg.zscore_limit, vmax=cfg.zscore_limit,
                           shading='flat', rasterized=True)
        ax.set(xlim=(0, max_minutes), ylim=(n + .5, .5), xlabel=result['time_label'],
               ylabel='Neuron rank', yticks=[1, n], xticks=np.arange(0, max_minutes + 1, 20))
        ax.set_title(f'{result["label"]} · {n} units', fontsize=11, pad=9)
        if result['opto_min'] is not None and 0 < result['opto_min'] < result['minutes'][-1]:
            ax.axvline(result['opto_min'], color='#333333', ls='--', lw=1)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_axis_off()
    bar = fig.colorbar(im, cax=fig.add_axes([.91, .25, .018, .50]))
    bar.set_label('Firing rate · Within-neuron z-score', fontsize=12)
    fig.suptitle(f'Firing rate across recordings · {cfg.bin_minutes:g}-minute bins\n'
                 'Rows ordered from increasing to decreasing trends · Dashed line: optotagging starts',
                 fontsize=16, y=.98)
    fig.savefig(path, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(path.resolve(), flush=True)


def run_all_recordings(cfg):
    """Cover every input file, reporting empty and single-bin recordings explicitly."""
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    sources = sorted(Path(cfg.root).glob('*.h5'))
    if not sources:
        raise FileNotFoundError(f'No recordings under {cfg.root}')
    inventory = []
    for source in sources:
        with Recording(source) as recording:
            units = recording.units
            n = int(units.decoder_label.isin(list(cfg.sorting)).sum())
            info = recording.info
            entry = dict(source=str(source), recording_id=source.stem, animal=info['animal'],
                         session=info['session'], segment=info['recording'], units=n)
            if not n:
                entry.update(status='no_sua_mua_units', reason='No units labeled SUA or MUA')
            else:
                known = info.get('origin_s') is not None and info.get('duration_s') is not None
                bounds = recording.intervals('full') if known else recording._interval('spikes/domain')
                duration = float(bounds[-1, 1] - bounds[0, 0])
                bins = int(np.ceil(duration / (float(cfg.bin_minutes) * 60)))
                entry.update(duration_min=duration / 60, bins=bins, clock_known=known,
                             status='row_zscore' if bins >= 2 else 'raw_hz_only',
                             reason='' if bins >= 2 else 'Only one partial bin; z-score and slope undefined')
            inventory.append(entry)
    inventory.sort(key=lambda e: (e['session'], e['animal'], e['segment']))
    panels, errors = [], []
    for entry in inventory:
        if entry['status'] == 'no_sua_mua_units':
            continue
        row_zscore = entry['status'] == 'row_zscore'
        label = f'{entry["session"][:10]} · Mouse {entry["animal"]}\n{entry["segment"]}'
        settings = OmegaConf.create(dict(source=entry['source'], output=str(output / entry['recording_id']),
            session_label=label, bin_minutes=cfg.bin_minutes, sorting=list(cfg.sorting),
            row_zscore=row_zscore, row_order='slope' if row_zscore else 'mean_rate',
            zscore_limit=cfg.zscore_limit, dpi=cfg.dpi))
        try:
            result = run(settings)
            entry['figure'] = str(result['path'])
            entry['optotagging_start_min'] = result['opto_min']
            if row_zscore:
                result['label'] = f'{entry["session"][:10]} · {entry["animal"]}\n{entry["segment"]}'
                panels.append(result)
        except Exception as error:
            entry.update(status='error', reason=f'{type(error).__name__}: {error}')
            errors.append(entry['reason'])
            print(f'Could not plot {entry["recording_id"]}: {entry["reason"]}', flush=True)
    coverage = pd.DataFrame(inventory)
    coverage.to_csv(output / 'recording_coverage.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    for start in range(0, len(panels), 6):
        plot_overview(panels[start:start + 6], cfg, output / f'recordings_overview_{start // 6 + 1:02d}.png')
    print(coverage.status.value_counts().to_string(), flush=True)
    if errors:
        raise RuntimeError(f'{len(errors)} recordings failed; see recording_coverage.csv')
