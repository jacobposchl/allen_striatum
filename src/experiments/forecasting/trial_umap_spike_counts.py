"""Post-cue population spike counts on unchanged per-session trial-state UMAPs."""
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import torch

from src.common.analysis import sha256
from src.data.recording import Recording


def count_postcue_spikes(frame, recording, units):
    trials = recording.trials.iloc[frame.trial_index.to_numpy()]
    cue = trials.goCue_start_time.to_numpy(float)
    start = frame.context_start_source_s.to_numpy(float)
    end = frame.forecast_start_source_s.to_numpy(float)
    if (not np.isfinite(np.concatenate([cue, start, end])).all()
            or not ((cue <= end) & (end < trials.stop_time.to_numpy()) & (start < end)).all()):
        raise ValueError('State windows and trial timestamps disagree')
    postcue_start = np.maximum(cue, start)
    postcue_counts = np.zeros(len(frame), dtype=np.int64)
    full_counts = np.zeros(len(frame), dtype=np.int64)
    for unit in units.itertuples():
        spikes = recording.spikes(int(unit.source_unit_row), float(start.min()), float(end.max()))
        upper = np.searchsorted(spikes, end, side='left')
        postcue_counts += upper - np.searchsorted(spikes, postcue_start, side='left')
        full_counts += upper - np.searchsorted(spikes, start, side='left')
    expected = np.rint(frame.population_rate_hz.to_numpy() * len(units) * (end - start)).astype(np.int64)
    if not np.array_equal(full_counts, expected):
        raise ValueError('Raw population spike counts disagree with the saved dynamic-state inputs')
    if (postcue_counts < 0).any() or (postcue_counts > full_counts).any():
        raise ValueError('Invalid post-cue spike counts')
    entirely_postcue = start >= cue
    if not np.array_equal(postcue_counts[entirely_postcue], full_counts[entirely_postcue]):
        raise ValueError('A fully post-cue window lost spikes')
    result = frame.copy()
    result['cue_source_s'] = cue
    result['postcue_count_start_source_s'] = postcue_start
    result['postcue_duration_s'] = end - postcue_start
    result['postcue_spike_count'] = postcue_counts
    result['full_window_spike_count'] = full_counts
    result['population_units'] = len(units)
    return result


def draw_session(ax, frame, norm, seed, size):
    points = frame.sample(frac=1, random_state=seed)
    artist = ax.scatter(points.session_umap_1, points.session_umap_2, c=points.postcue_spike_count,
                         cmap='viridis', norm=norm, s=size, alpha=.9, linewidths=0)
    ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    return artist


def plot_sessions(frame, output, cfg):
    groups = list(frame.groupby('session_key', sort=False))
    norm = Normalize(vmin=0, vmax=max(1, int(frame.postcue_spike_count.max())))
    nrows = int(np.ceil(len(groups) / 3))
    overview, axes = plt.subplots(nrows, 3, figsize=(16, 4.6 * nrows + 1.6), squeeze=False)
    overview.subplots_adjust(top=.88, bottom=.18, left=.04, right=.98, hspace=.35, wspace=.22)
    footer = ('Spikes summed over the model’s neurons in [max(cue, window start), window end).\n'
              'Fixed session UMAP coordinates. Shared linear count scale; windows crossing the cue have shorter post-cue durations.')
    links = []
    for ax, (key, part) in zip(axes.flat, groups):
        unit_counts = sorted(part.population_units.unique())
        units = '/'.join(str(n) for n in unit_counts)
        title = f'{part.animal.iloc[0]} · {part.session.iloc[0][:10]}'
        subtitle = f'{len(part):,} states · {units} neurons'
        artist = draw_session(ax, part, norm, int(cfg.seed), size=7)
        ax.set_title(title + '\n' + subtitle, fontsize=12)
        fig, axis = plt.subplots(figsize=(8, 8))
        fig.subplots_adjust(left=.08, right=.96, top=.86, bottom=.25)
        single = draw_session(axis, part, norm, int(cfg.seed), size=11)
        fig.suptitle(f'{title}\nPost-cue spikes within each 1 s state window · {subtitle}', fontsize=13, y=.97)
        color_axis = fig.add_axes([.23, .13, .54, .022])
        bar = fig.colorbar(single, cax=color_axis, orientation='horizontal', label='Population spike count after cue')
        bar.solids.set_alpha(1)
        fig.text(.5, .025, footer, ha='center', fontsize=8, linespacing=1.5)
        relative = f'per_session/{key}.png'
        fig.savefig(output / relative, dpi=int(cfg.dpi), facecolor='white')
        plt.close(fig)
        links.append((title, relative))
    for ax in list(axes.flat)[len(groups):]:
        ax.axis('off')
    color_axis = overview.add_axes([.28, .11, .44, .019])
    bar = overview.colorbar(artist, cax=color_axis, orientation='horizontal', label='Population spike count after cue · shared linear scale')
    bar.solids.set_alpha(1)
    overview.suptitle('Trial-only dynamic population states · post-cue spike count\n'
                      'Each session shown separately; original UMAP coordinates retained', fontsize=18, y=.98)
    overview.text(.5, .025, footer, ha='center', fontsize=10, linespacing=1.5)
    overview.savefig(output / 'per_session_postcue_spikes.png', dpi=int(cfg.dpi), facecolor='white')
    plt.close(overview)
    return links, int(norm.vmax)


def run(cfg):
    maps = Path(cfg.source).resolve()
    settings = OmegaConf.load(maps / 'config.yaml')
    source = Path(settings.source).resolve()
    training = OmegaConf.load(source / 'config.yaml')
    checkpoint = torch.load(source / 'checkpoint.pt', map_location='cpu', weights_only=False)
    frame = pd.read_csv(maps / 'coordinates.csv')
    original = pd.read_csv(source / 'dynamic_windows.csv')
    pd.testing.assert_frame_equal(frame[original.columns], original.iloc[frame.source_row].reset_index(drop=True))
    if frame.source_row.duplicated().any() or not frame.trial_usable.all():
        raise ValueError('Expected unique, usable trial-state windows')
    tables = []
    for key, part in frame.groupby('recording_id', sort=False):
        units = pd.read_csv(source / 'recordings' / key / 'units.csv')
        expected = checkpoint['recordings'][key]
        if units.global_unit_id.tolist() != expected['global_unit_ids']:
            raise ValueError(f'Neuron selection changed since training: {key}')
        with Recording(Path(training.recording_root) / f'{key}.h5') as recording:
            if recording.identity != expected['source_identity']:
                raise ValueError(f'Recording changed since training: {key}')
            if recording.units.iloc[units.source_unit_row.to_numpy()].global_unit_id.tolist() != units.global_unit_id.tolist():
                raise ValueError(f'Source unit rows do not match neuron identities: {key}')
            counted = count_postcue_spikes(part, recording, units)
            tables.append(counted)
            print(f'{recording.info["session"][:10]}: {len(part):,} states; '
                  f'post-cue counts {counted.postcue_spike_count.min()}–{counted.postcue_spike_count.max()}; '
                  'full-window counts verified against model inputs', flush=True)
    result = pd.concat(tables).loc[frame.index]
    pd.testing.assert_frame_equal(result[frame.columns], frame)
    output = maps / 'postcue_spike_counts'
    output.mkdir(parents=True, exist_ok=False)
    (output / 'per_session').mkdir()
    result.to_csv(output / 'coordinates_with_postcue_counts.csv', index=False)
    links, maximum = plot_sessions(result, output, cfg)
    saved = OmegaConf.to_container(cfg, resolve=True)
    saved.update(source_coordinates_sha256=sha256(maps / 'coordinates.csv'),
                 count_interval='[max(go cue, context start), context end)',
                 population='Exact model neuron population; silent neurons retained',
                 color_scale='linear', color_min=0, color_max=maximum,
                 coordinates='unchanged independent session UMAPs',
                 excluded_session_dates=list(settings.get('exclude_session_dates', [])))
    OmegaConf.save(OmegaConf.create(saved), output / 'config.yaml')
    page = ['<!doctype html><meta charset="utf-8"><title>Post-cue spikes on session UMAPs</title>',
            '<style>body{font:16px/1.6 system-ui;max-width:1450px;margin:30px auto;padding:20px}img{max-width:100%}</style>',
            '<h1>Session UMAPs colored by post-cue spike count</h1>',
            f'<p>All {len(result):,} trial states from {result.session_key.nunique()} sessions. '
            f'Excluded session dates remain: {escape(str(saved["excluded_session_dates"]))}. '
            'No UMAP was refitted; each session retains its original trial-only coordinates.</p>',
            '<p>For each dot, count spikes across the exact neuron population used by the model from '
            'max(cue onset, context start) up to, but not including, the context endpoint. '
            'These are raw counts, without division by duration or neuron number. '
            'States whose contexts straddle the cue contain less than one second of post-cue activity. '
            'Neuron counts are shown because the populations differ across sessions.</p>',
            f'<p>All figures share a linear 0–{maximum:,} spike color scale, without clipping. '
            'Raw full-window spike counts were independently checked against the saved population firing rates '
            'and neuron counts for every plotted state.</p>',
            '<p><a href="coordinates_with_postcue_counts.csv">Coordinates, spike counts, and post-cue durations</a> · '
            '<a href="../index.html">Choice/outcome maps</a></p>',
            '<a href="per_session_postcue_spikes.png"><img src="per_session_postcue_spikes.png"></a>']
    for title, relative in links:
        page.append(f'<h2>{escape(title)}</h2><a href="{relative}"><img src="{relative}"></a>')
    (output / 'index.html').write_text('\n'.join(page))
    print(f'Completed: {output / "index.html"}', flush=True)
