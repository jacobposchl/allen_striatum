"""One-second population windows, with elapsed time measured from the last cue."""
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import torch

from src.common.analysis import sha256
from src.data.recording import Recording
from src.models.population_forecast import PopulationForecastNuCLR


def elapsed_since_cue(times, trials):
    """Use the latest finite recorded cue at or before each context endpoint."""
    valid = np.flatnonzero(np.isfinite(trials.goCue_start_time.to_numpy()))
    order = np.argsort(trials.goCue_start_time.to_numpy()[valid])
    trial_rows = valid[order]
    cues = trials.goCue_start_time.to_numpy()[trial_rows]
    if not len(cues) or np.any(np.diff(cues) <= 0):
        raise ValueError('Need distinct finite trial cues')
    index = np.searchsorted(cues, times, side='right') - 1
    known = index >= 0
    previous = np.full(len(times), np.nan)
    previous[known] = cues[index[known]]
    rows = np.full(len(times), -1, dtype=int)
    rows[known] = trial_rows[index[known]]
    return times - previous, previous, rows


@torch.inference_mode()
def encode_windows(cfg, source, selection, checkpoint):
    training = OmegaConf.create(checkpoint['config'])
    dt, width = float(training.bin_size_s), int(training.model.time_bins)
    if not np.isclose(dt * width, 1.):
        raise ValueError('This checkpoint does not use one-second contexts')
    model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    old_windows = pd.read_csv(source / 'dynamic_windows.csv')
    with np.load(source / 'cache/dynamic_states.npz') as cache:
        old_states = cache['states']
    tables, encoded, inventory = [], [], []
    for key in selection.recording_id.unique():
        units = pd.read_csv(source / 'recordings' / key / 'units.csv')
        parts = pd.read_csv(source / 'recordings' / key / 'partitions.csv')
        expected = checkpoint['recordings'][key]
        if units.global_unit_id.tolist() != expected['global_unit_ids']:
            raise ValueError(f'Neuron selection differs from training: {key}')
        low, high = float(parts.start_source_s.min()), float(parts.stop_source_s.max())
        bins = int(parts.stop_bin.max())
        if not np.isclose(low + bins * dt, high, rtol=0, atol=1e-7):
            raise ValueError('Saved recording interval and bin count disagree')
        edges = low + np.arange(bins + 1) * dt
        starts = np.arange(0, bins - width + 1, width)
        print(f'Encoding {key}: {len(starts):,} consecutive 1 s windows, {len(units)} neurons', flush=True)
        with Recording(Path(training.recording_root) / f'{key}.h5') as recording:
            if recording.identity != expected['source_identity']:
                raise ValueError(f'Recording changed since training: {key}')
            counts = np.empty((len(units), bins), dtype=np.uint16)
            for row, unit in enumerate(units.itertuples()):
                spikes = recording.spikes(int(unit.source_unit_row), low, high)
                values = np.diff(np.searchsorted(spikes, edges, side='left'))
                if values.max(initial=0) > np.iinfo(np.uint16).max:
                    raise ValueError('Spike count overflow')
                counts[row] = values
            # Reproduce a previously exported state before using the new grid.
            reference = old_windows[old_windows.recording_id.eq(key)].iloc[0]
            start = int(reference.start_bin)
            example = torch.as_tensor(counts[:, start:start + width][None], dtype=torch.float32, device=cfg.device)
            reproduced = model(example).population_state.cpu().numpy()[0]
            np.testing.assert_allclose(reproduced, old_states[reference.name], rtol=2e-5, atol=2e-5)
            local_states, rates = [], []
            for first in range(0, len(starts), cfg.batch_size):
                batch = np.stack([counts[:, start:start + width] for start in starts[first:first + cfg.batch_size]])
                tensor = torch.as_tensor(batch, dtype=torch.float32, device=cfg.device)
                local_states.append(model(tensor).population_state.cpu().numpy())
                rates.extend((tensor.mean((1, 2)) / dt).cpu().numpy())
            end_times = low + (starts + width) * dt
            elapsed, cues, trial_rows = elapsed_since_cue(end_times, recording.trials)
            table = pd.DataFrame(dict(recording_id=key, animal=recording.info['animal'],
                                      session=recording.info['session'], start_bin=starts,
                                      context_start_source_s=low + starts * dt,
                                      context_end_source_s=end_times, population_rate_hz=rates,
                                      seconds_since_last_cue=elapsed, last_cue_source_s=cues,
                                      last_cue_trial_index=trial_rows, partition='gap_or_crossing'))
            for part in parts.itertuples():
                inside = (starts >= part.start_bin) & (starts + width <= part.stop_bin)
                table.loc[inside, 'partition'] = part.partition
            table['session_key'] = table.animal.astype(str) + '_' + table.session
            table['session_time_fraction'] = (end_times - low) / (high - low)
            inventory.append(dict(recording_id=key, animal=recording.info['animal'], session=recording.info['session'],
                                  windows=len(starts), neurons=len(units), start_source_s=low, stop_source_s=high,
                                  trailing_seconds_omitted=high - end_times[-1],
                                  windows_before_first_cue=int(np.isnan(elapsed).sum()),
                                  source_identity=recording.identity))
            tables.append(table)
            encoded.append(np.concatenate(local_states))
    frame = pd.concat(tables, ignore_index=True)
    frame.insert(0, 'state_row', np.arange(len(frame)))
    states = np.concatenate(encoded)
    if states.shape != (len(frame), training.model.forecast_state_dim) or not np.isfinite(states).all():
        raise ValueError('Invalid one-second dynamic states')
    return frame, states, pd.DataFrame(inventory)


def draw_elapsed(ax, frame, prefix, norm, seed, size):
    points = frame.sample(frac=1, random_state=seed)
    unknown = points.seconds_since_last_cue.isna()
    x, y = f'{prefix}_umap_1', f'{prefix}_umap_2'
    ax.scatter(points.loc[unknown, x], points.loc[unknown, y], color='#c9c9c9', s=size, alpha=.65, linewidths=0)
    known = points.loc[~unknown]
    artist = ax.scatter(known[x], known[y], c=known.seconds_since_last_cue,
                        cmap='viridis', norm=norm, s=size, alpha=.8, linewidths=0)
    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[], aspect='equal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    return artist


def colorbar(fig, artist, ax=None, cax=None):
    bar = fig.colorbar(artist, ax=ax, cax=cax, orientation='horizontal', fraction=.045, pad=.09)
    bar.set_ticks([v for v in [0, 1, 2, 5, 10, 20, 60, 120] if v <= artist.norm.vmax])
    bar.set_label('Seconds since the most recent trial cue · log1p color scale')
    bar.solids.set_alpha(1)


def plot_maps(frame, output, seed):
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=frame.seconds_since_last_cue.max())
    gray = Line2D([], [], marker='o', linestyle='', color='#c9c9c9', label='Before the first recorded cue')
    note = ('One dot = 1 s of activity; consecutive windows with 1 s stride. Color measured at the window end.\n'
            'Includes trial and between-trial time. Cue timestamps color the map only; no labels enter UMAP.')
    fig, ax = plt.subplots(figsize=(11, 10))
    fig.subplots_adjust(top=.85, bottom=.23, left=.07, right=.95)
    artist = draw_elapsed(ax, frame, 'pooled', norm, seed, 3)
    colorbar(fig, artist, ax=ax)
    fig.suptitle(f'Population states · time since the last trial cue\n'
                 f'{len(frame):,} one-second windows · {frame.session_key.nunique()} sessions · April 8 excluded', fontsize=17, y=.97)
    fig.legend(handles=[gray], loc='lower center', bbox_to_anchor=(.5, .10), frameon=False)
    fig.text(.5, .035, note, ha='center', fontsize=10)
    fig.savefig(output / 'pooled_time_since_cue.png', dpi=180, facecolor='white')
    plt.close(fig)
    groups = list(frame.groupby('session_key', sort=False))
    overview, axes = plt.subplots(int(np.ceil(len(groups) / 3)), 3, figsize=(15, 11), squeeze=False)
    overview.subplots_adjust(left=.035, right=.98, top=.85, bottom=.17, hspace=.35, wspace=.2)
    links = []
    for ax, (key, group) in zip(axes.flat, groups):
        title = f'{group.animal.iloc[0]} · {group.session.iloc[0][:10]} · {len(group):,} windows'
        artist = draw_elapsed(ax, group, 'session', norm, seed, 3)
        ax.set_title(title, fontsize=10)
        fig, axis = plt.subplots(figsize=(9, 9))
        fig.subplots_adjust(top=.86, bottom=.23, left=.08, right=.95)
        local = draw_elapsed(axis, group, 'session', norm, seed, 4)
        colorbar(fig, local, ax=axis)
        fig.suptitle(title + '\nTime since the most recent trial cue', fontsize=15, y=.97)
        fig.legend(handles=[gray], loc='lower center', bbox_to_anchor=(.5, .10), frameon=False)
        fig.text(.5, .035, note, ha='center', fontsize=8)
        relative = f'per_session/{key}.png'
        fig.savefig(output / relative, dpi=180, facecolor='white')
        plt.close(fig)
        links.append((title, relative))
    for ax in list(axes.flat)[len(groups):]:
        ax.axis('off')
    overview.suptitle('Population states · seconds since the most recent trial cue\n'
                       'Consecutive 1 s windows · independent session UMAPs · April 8 excluded', fontsize=18, y=.97)
    overview.legend(handles=[gray], loc='upper center', bbox_to_anchor=(.5, .91), frameon=False)
    color_axis = overview.add_axes([.30, .10, .40, .018])
    colorbar(overview, artist, cax=color_axis)
    overview.text(.5, .025, note + '\nIndependent session maps do not share axis positions or orientation.', ha='center', fontsize=9)
    overview.savefig(output / 'per_session_time_since_cue.png', dpi=180, facecolor='white')
    plt.close(overview)
    return links


def run(cfg):
    import umap
    if min(cfg.batch_size, cfg.cpu_threads) < 1 or cfg.umap.neighbors < 2:
        raise ValueError('Invalid batch, thread, or UMAP settings')
    source, output = Path(cfg.source).resolve(), Path(cfg.output).resolve()
    selection = pd.read_csv(cfg.session_selection)
    if selection.empty or selection.session.str.startswith('2025-04-08').any():
        raise ValueError('Expected a nonempty session selection excluding April 8')
    checkpoint = torch.load(source / 'checkpoint.pt', map_location='cpu', weights_only=False)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    (output / 'per_session').mkdir()
    frame, states, inventory = encode_windows(cfg, source, selection, checkpoint)
    np.savez_compressed(output / 'cache/dynamic_states.npz', states=states)
    frame.to_csv(output / 'coordinates.csv', index=False)
    inventory.to_csv(output / 'recordings.csv', index=False)
    options = dict(n_neighbors=int(cfg.umap.neighbors), min_dist=float(cfg.umap.min_dist),
                   metric=cfg.umap.metric, random_state=int(cfg.seed), n_jobs=1)
    print(f'Fitting pooled UMAP: {len(frame):,} one-second windows', flush=True)
    frame[['pooled_umap_1', 'pooled_umap_2']] = umap.UMAP(**options).fit_transform(states)
    for key, group in frame.groupby('session_key', sort=False):
        print(f'Fitting session UMAP: {key}', flush=True)
        frame.loc[group.index, ['session_umap_1', 'session_umap_2']] = umap.UMAP(**options).fit_transform(states[group.index])
    if not np.isfinite(frame[['pooled_umap_1', 'pooled_umap_2', 'session_umap_1', 'session_umap_2']]).all().all():
        raise ValueError('Nonfinite UMAP coordinates')
    frame.to_csv(output / 'coordinates.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(checkpoint_sha256=sha256(source / 'checkpoint.pt'),
                    session_selection_sha256=sha256(Path(cfg.session_selection)), umap_version=umap.__version__,
                    window_seconds=1., stride_seconds=1., state_dimensions=states.shape[1],
                    domain='original continuous pre-opto interval, including partition gaps and crossing windows; descriptive only',
                    time_reference='context endpoint minus latest recorded cue at or before endpoint; all finite trial cues',
                    unknown='no cue at or before endpoint; kept in UMAP and shown gray',
                    normalization='raw states, no preprocessing; elapsed-time colors use log1p without clipping')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    links = plot_maps(frame, output, int(cfg.seed))
    unknown = int(frame.seconds_since_last_cue.isna().sum())
    page = ['<!doctype html><meta charset="utf-8"><title>One-second states: time since cue</title>',
            '<style>body{font:16px/1.6 system-ui;max-width:1400px;margin:30px auto;padding:20px}img{max-width:100%}</style>',
            '<h1>Population states colored by time since the latest trial cue</h1>',
            f'<p>{len(frame):,} nonoverlapping one-second contexts, with a one-second stride, across '
            f'{frame.session_key.nunique()} sessions. April 8 remains excluded. The fixed-identity forecasting '
            'checkpoint was used for new inference; training was not repeated. A previously exported state '
            'was reproduced in each recording to verify the input and inference path.</p>',
            '<p>All complete windows in the original continuous pre-opto interval are included, both during and '
            'between trials, including windows in dynamic-training partition gaps. Less than one trailing second '
            'per recording is omitted when it does not form a complete window. These maps are descriptive.</p>',
            '<p>Color = window-end timestamp minus the most recent cue timestamp at or before that endpoint. '
            'All finite recorded cues reset the clock, including no-response trials and trials excluded from '
            'the earlier choice/outcome audit. A window can straddle a cue. No future cue is used. '
            f'{unknown:,} windows before the first cue are shown gray and remain in the UMAP fit. '
            'Elapsed-time colors share one log1p scale in seconds, without clipping long intervals.</p>',
            f'<p>UMAP: raw {states.shape[1]}D states, {escape(str(cfg.umap.metric))} distance, '
            f'{cfg.umap.neighbors} neighbors, minimum distance {cfg.umap.min_dist}, seed {cfg.seed}. '
            'One pooled fit and independent session fits; trial timing only colors the points.</p>',
            '<p><a href="coordinates.csv">Coordinates, timestamps, and elapsed seconds</a> · '
            '<a href="recordings.csv">Recording coverage</a></p>',
            '<h2>All sessions pooled</h2><a href="pooled_time_since_cue.png"><img src="pooled_time_since_cue.png"></a>',
            '<h2>Separate sessions</h2><a href="per_session_time_since_cue.png"><img src="per_session_time_since_cue.png"></a>']
    for title, relative in links:
        page.append(f'<h2>{escape(title)}</h2><a href="{relative}"><img loading="lazy" src="{relative}"></a>')
    (output / 'index.html').write_text('\n'.join(page))
    print(inventory.to_string(index=False), flush=True)
    print(f'Completed: {output / "index.html"}', flush=True)
