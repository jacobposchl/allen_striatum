"""Retrospective task labels on existing pooled and per-session dynamic UMAPs."""
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import torch

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.forecasting.dynamic_umap import label_windows, BACKGROUND, UNKNOWN


PALETTES = {
    'choice': {BACKGROUND: '#dedede', UNKNOWN: '#8c8c8c', 'Left': '#2166ac', 'Right': '#df7c22'},
    'outcome': {BACKGROUND: '#dedede', UNKNOWN: '#8c8c8c', 'Rewarded': '#16916b', 'Omission': '#ad4c91'},
}
TITLES = {'choice': 'Trial choice', 'outcome': 'Trial outcome'}
FOOTER = ('Same UMAP coordinates as the time/rate views; no refitting. '
          'Labels describe the trial containing the end of each 1 s context.\n'
          'Trial interval: cue inclusive to trial end exclusive. Choice/outcome labels are retrospective.')


def label_recording_windows(frame, recording):
    trials, info = audit_trials(recording)
    # The export uses source-clock timestamps; the task audit returns relative times.
    relative_times = frame.forecast_start_source_s.to_numpy() - info['clock']['origin_s']
    labels = label_windows(relative_times, trials)
    labels['outcome'] = labels.outcome.replace({'Unrewarded': 'Omission'})
    result = frame.copy()
    result[['trial_index', 'choice', 'outcome']] = labels[['trial_index', 'choice', 'outcome']].to_numpy()
    result['trial_index'] = result.trial_index.astype(int)
    inside = result.trial_index.ge(0)
    raw = recording.trials.iloc[result.loc[inside, 'trial_index']]
    times = result.loc[inside, 'forecast_start_source_s'].to_numpy()
    if not ((times >= raw.goCue_start_time.to_numpy()) & (times < raw.stop_time.to_numpy())).all():
        raise ValueError('Trial assignments disagree with the original source-clock intervals')
    for name, expected in [('Left', 0), ('Right', 1)]:
        selected = result.choice.eq(name)
        indices = result.loc[selected, 'trial_index'].to_numpy()
        if not recording.trials.iloc[indices].animal_response.eq(expected).all():
            raise ValueError('Choice colors disagree with the original task labels')
    result['trial_usable'] = False
    result.loc[inside, 'trial_usable'] = trials.iloc[result.loc[inside, 'trial_index']].usable.to_numpy()
    summary = dict(recording_id=recording.info['id'], animal=recording.info['animal'],
                   session=recording.info['session'], trials=len(trials),
                   usable_choice_trials=int((trials.usable & trials.animal_response.isin([0, 1])).sum()),
                   windows=len(result), left_windows=int(result.choice.eq('Left').sum()),
                   right_windows=int(result.choice.eq('Right').sum()),
                   rewarded_windows=int(result.outcome.eq('Rewarded').sum()),
                   omission_windows=int(result.outcome.eq('Omission').sum()),
                   outside_trial_windows=int(result.choice.eq(BACKGROUND).sum()),
                   invalid_or_no_response_windows=int(result.choice.eq(UNKNOWN).sum()))
    return result, summary


def draw_map(ax, frame, color, coordinate_prefix, seed, size=4):
    columns = [f'{coordinate_prefix}_umap_1', f'{coordinate_prefix}_umap_2']
    palette = PALETTES[color]
    # Draw all valid labels together in random order so neither class hides the other.
    for selected, alpha in [(frame[color].isin([BACKGROUND, UNKNOWN]), .45),
                            (~frame[color].isin([BACKGROUND, UNKNOWN]), .85)]:
        points = frame[selected].sample(frac=1, random_state=seed)
        ax.scatter(points[columns[0]], points[columns[1]], c=points[color].map(palette),
                   s=size, alpha=alpha, linewidths=0)
    ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal')
    for spine in ax.spines.values():
        spine.set_visible(False)


def legend_handles(color, include_background=True):
    palette = PALETTES[color]
    names = [name for name in palette if name not in (BACKGROUND, UNKNOWN)]
    if include_background:
        names += [BACKGROUND, UNKNOWN]
    return [Line2D([], [], marker='o', linestyle='', markersize=6, color=palette[name], label=name)
            for name in names]


def plot_task_maps(frame, output, seed, *, trial_only=False):
    sessions = list(frame.groupby('session_key', sort=False))
    session_links = []
    footer = (('Fresh UMAP fit using valid trial states only; no between-trial windows. '
               'Each point retains its original 1 s context.\n'
               'Trial interval: cue inclusive to trial end exclusive at the context endpoint. Labels are retrospective.')
              if trial_only else FOOTER)
    prefix = 'Trial-only dynamic population states' if trial_only else 'Dynamic population states'
    for color in ['choice', 'outcome']:
        rows = int(np.ceil(len(sessions) / 3))
        overview, axes = plt.subplots(rows, 3, figsize=(15, 5 * rows + 1), squeeze=False)
        overview.subplots_adjust(top=.82, bottom=.13, left=.04, right=.98, hspace=.3, wspace=.2)
        for ax, (key, part) in zip(axes.flat, sessions):
            title = f'{part.animal.iloc[0]} · {part.session.iloc[0][:10]}'
            n_valid = int((~part[color].isin([BACKGROUND, UNKNOWN])).sum())
            subtitle = (f'{len(part):,} states · {part[["recording_id", "trial_index"]].drop_duplicates().shape[0]:,} trials'
                        if trial_only else f'{n_valid:,} labeled / {len(part):,} windows')
            draw_map(ax, part, color, 'session', seed)
            ax.set_title(f'{title}\n{subtitle}', fontsize=11)
            fig, axis = plt.subplots(figsize=(8, 8))
            fig.subplots_adjust(top=.86, bottom=.21, left=.08, right=.96)
            draw_map(axis, part, color, 'session', seed, size=6)
            fig.suptitle(f'{title} · {TITLES[color]}\n{subtitle}', fontsize=15, y=.97)
            fig.legend(handles=legend_handles(color, not trial_only), loc='lower center', bbox_to_anchor=(.5, .10),
                       ncol=2, frameon=False, fontsize=10)
            fig.text(.5, .025, footer, ha='center', fontsize=7.5)
            relative = f'per_session/{key}_{color}.png'
            fig.savefig(output / relative, dpi=180, facecolor='white')
            plt.close(fig)
            session_links.append((key, color, title, relative))
        for ax in list(axes.flat)[len(sessions):]:
            ax.axis('off')
        overview.suptitle(f'{prefix} · {TITLES[color].lower()}\n'
                          'Sessions with available task labels; independent session UMAPs', fontsize=18, y=.98)
        overview.legend(handles=legend_handles(color, not trial_only), loc='upper center', bbox_to_anchor=(.5, .925),
                        ncol=4, frameon=False, fontsize=11)
        overview.text(.5, .025, footer, ha='center', fontsize=10)
        overview.savefig(output / f'per_session_{color}.png', dpi=180, facecolor='white')
        plt.close(overview)
        fig, ax = plt.subplots(figsize=(9, 9))
        fig.subplots_adjust(top=.87, bottom=.20, left=.08, right=.96)
        draw_map(ax, frame, color, 'pooled', seed, size=3)
        fig.suptitle(f'{"Trial-only pooled" if trial_only else "Pooled"} dynamic states · {TITLES[color].lower()}\n'
                     f'{len(sessions)} labeled sessions · {len(frame):,} windows', fontsize=17, y=.97)
        fig.legend(handles=legend_handles(color, not trial_only), loc='lower center', bbox_to_anchor=(.5, .10),
                   ncol=2, frameon=False)
        pooled_note = ('Fresh pooled fit across the valid trial states from all labeled sessions.' if trial_only
                       else 'Coordinates retained from the original all-session pooled UMAP.')
        fig.text(.5, .025, footer + '\n' + pooled_note,
                 ha='center', fontsize=8)
        fig.savefig(output / f'pooled_{color}.png', dpi=180, facecolor='white')
        plt.close(fig)
    return session_links


def run(cfg):
    source, maps = Path(cfg.source).resolve(), Path(cfg.output).resolve()
    output = maps / 'task_coloring'
    saved_settings = OmegaConf.load(maps / 'config.yaml')
    if saved_settings.source_windows_sha256 != sha256(source / 'dynamic_windows.csv'):
        raise ValueError('The dynamic window export has changed since fitting UMAP')
    frame = pd.read_csv(maps / 'coordinates.csv')
    original = pd.read_csv(source / 'dynamic_windows.csv')
    pd.testing.assert_frame_equal(frame[original.columns], original)
    training = OmegaConf.load(source / 'config.yaml')
    checkpoint = torch.load(source / 'checkpoint.pt', map_location='cpu', weights_only=False)
    labeled, summaries, inventory = [], [], []
    for key, part in frame.groupby('recording_id', sort=False):
        with Recording(Path(training.recording_root) / f'{key}.h5') as recording:
            if recording.identity != checkpoint['recordings'][key]['source_identity']:
                raise ValueError(f'Recording changed since training: {key}')
            available = recording.availability['trials']
            inventory.append(dict(recording_id=key, animal=recording.info['animal'],
                                  session=recording.info['session'], task_labels_available=available))
            if not available:
                continue
            table, summary = label_recording_windows(part, recording)
            labeled.append(table)
            summaries.append(summary)
            print(f'Labeled {key}: {summary["left_windows"] + summary["right_windows"]:,} valid trial windows', flush=True)
    if not labeled:
        raise ValueError('No task labels available for the exported sessions')
    table = pd.concat(labeled, ignore_index=True)
    coordinates = ['pooled_umap_1', 'pooled_umap_2', 'session_umap_1', 'session_umap_2']
    if not np.array_equal(table[coordinates].to_numpy(), frame.iloc[table.source_row][coordinates].to_numpy()):
        raise ValueError('UMAP coordinates changed while labeling')
    if not table.choice.isin(PALETTES['choice']).all() or not table.outcome.isin(PALETTES['outcome']).all():
        raise ValueError('Unexpected task labels')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'per_session').mkdir()
    table.to_csv(output / 'coordinates_with_task_labels.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'label_counts_by_recording.csv', index=False)
    pd.DataFrame(inventory).to_csv(output / 'task_label_availability.csv', index=False)
    links = plot_task_maps(table, output, int(cfg.seed))
    page = ['<!doctype html><meta charset="utf-8"><title>Dynamic UMAP task colors</title>',
            '<style>body{font:16px/1.6 system-ui;max-width:1450px;margin:30px auto;padding:20px}'
            'img{max-width:100%}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}a{color:#17629b}</style>',
            '<h1>Dynamic population states colored by task choice and outcome</h1>',
            f'<p>{table.session_key.nunique()} sessions have task labels. All {len(table):,} exported windows '
            'from these sessions are retained. The other sessions have no trial tables and are omitted from these views.</p>',
            '<p>Every map retains its original coordinates. Pooled maps use the original all-session fit; '
            'session maps use the original independent fits. Labels do not affect UMAP. '
            'Each state summarizes 1 s of past activity. Its trial is assigned at the context endpoint '
            'using the interval [go cue, trial end). Source-clock window times are converted to the relative clock '
            'used by the established trial audit and checked against the raw source-clock trial intervals.</p>',
            '<p>Choice is left/right; outcome is rewarded/omission on usable choice trials. '
            'The existing task audit excludes ambiguous reward delivery, unmatched choice licks, '
            'automatic water, invalid timing, and associated history exclusions. No-response or excluded trials '
            'are darker gray; windows outside cue-to-end intervals are light gray. '
            'Colors label the eventual trial choice/outcome retrospectively, including windows before those events.</p>',
            '<p><a href="../index.html">Original time/rate maps</a> · '
            '<a href="coordinates_with_task_labels.csv">Coordinates and task labels</a> · '
            '<a href="label_counts_by_recording.csv">Label counts</a> · '
            '<a href="task_label_availability.csv">Availability for all recordings</a></p>',
            '<h2>Per-session choice</h2><a href="per_session_choice.png"><img src="per_session_choice.png"></a>',
            '<h2>Per-session outcome</h2><a href="per_session_outcome.png"><img src="per_session_outcome.png"></a>',
            '<h2>Pooled coordinates, labeled sessions</h2><div class="pair">'
            '<a href="pooled_choice.png"><img src="pooled_choice.png"></a>'
            '<a href="pooled_outcome.png"><img src="pooled_outcome.png"></a></div>']
    for key in table.session_key.unique():
        group = [link for link in links if link[0] == key]
        page.append(f'<h2>{escape(group[0][2])}</h2><div class="pair">')
        for _, color, _, relative in group:
            page.append(f'<a href="{relative}"><img loading="lazy" alt="{color}" src="{relative}"></a>')
        page.append('</div>')
    (output / 'index.html').write_text('\n'.join(page))
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print(f'Completed: {output / "index.html"}', flush=True)
