"""Cosine similarity of original dynamic states, sorted by condition and trial."""
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist, squareform

from src.common.analysis import sha256


CONDITIONS = [('Left', 'Rewarded'), ('Left', 'Omission'), ('Right', 'Rewarded'), ('Right', 'Omission')]
COLORS = ['#2166ac', '#8db9df', '#df7c22', '#f1bc87']


def cosine_similarity(states):
    if not np.isfinite(states).all() or np.any(np.linalg.norm(states, axis=1) <= 0):
        raise ValueError('Cosine similarity requires finite, nonzero dynamic states')
    matrix = 1 - squareform(pdist(states, metric='cosine'))
    if (not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T)
            or not np.allclose(np.diag(matrix), 1) or matrix.min() < -1 - 1e-6 or matrix.max() > 1 + 1e-6):
        raise ValueError('Invalid cosine similarity matrix')
    return matrix.astype(np.float32)


def plot_matrix(matrix, rows, output, *, title, unit, color_min, dpi):
    count = len(rows)
    fig = plt.figure(figsize=(13, 13))
    ax = fig.add_axes([.19, .19, .66, .66])
    image = ax.imshow(matrix, cmap='viridis', vmin=color_min, vmax=1,
                      interpolation='nearest', origin='upper', aspect='equal')
    boundaries, centers, names = [], [], []
    for group, (choice, outcome) in enumerate(CONDITIONS):
        indices = np.flatnonzero(rows.condition_id.to_numpy() == group)
        if not len(indices):
            continue
        low, high = indices[0] - .5, indices[-1] + .5
        boundaries.append(high)
        centers.append((low + high) / 2)
        names.append(f'{choice}\n{outcome.lower()}\n(n={len(indices):,})')
    for edge in boundaries[:-1]:
        ax.axvline(edge, color='white', lw=1.1)
        ax.axhline(edge, color='white', lw=1.1)
    ax.set(xticks=centers, xticklabels=names, yticks=centers, yticklabels=names,
           xlabel=f'{unit.capitalize()} · chronological trials within each choice/outcome group',
           ylabel=unit.capitalize())
    ax.tick_params(length=0, labelsize=10, pad=8)
    ax.tick_params(axis='y', pad=28)
    ax.xaxis.labelpad = 13
    ax.yaxis.labelpad = 14

    strip = fig.add_axes([.19, .858, .66, .012])
    strip.imshow(rows.condition_id.to_numpy()[None], aspect='auto', cmap=ListedColormap(COLORS),
                 vmin=0, vmax=3, interpolation='nearest')
    strip.set_axis_off()
    time_axis = fig.add_axes([.19, .88, .66, .016])
    time_axis.imshow(rows.session_time_fraction.to_numpy()[None], aspect='auto', cmap='cividis',
                     norm=Normalize(0, 1), interpolation='nearest')
    time_axis.set_axis_off()
    fig.text(.18, .888, 'Session time', ha='right', va='center', fontsize=9)
    fig.text(.19, .903, 'Time color: dark = early; yellow = late', fontsize=9)
    condition_axis = fig.add_axes([.174, .19, .008, .66])
    condition_axis.imshow(rows.condition_id.to_numpy()[:, None], aspect='auto', cmap=ListedColormap(COLORS),
                          vmin=0, vmax=3, interpolation='nearest', origin='upper')
    condition_axis.set_axis_off()
    if unit == 'windows':
        # A separate alternating strip marks trials without drawing hundreds of
        # grid lines over the similarity values.
        trial_axis = fig.add_axes([.19, .852, .66, .004])
        trial_axis.imshow((rows.trial_order.to_numpy() % 2)[None], aspect='auto',
                           cmap=ListedColormap(['#222222', '#eeeeee']), vmin=0, vmax=1,
                           interpolation='nearest')
        trial_axis.set_axis_off()
    color_axis = fig.add_axes([.885, .32, .019, .40])
    fig.colorbar(image, cax=color_axis, label='Cosine similarity · brighter = more similar')
    fig.suptitle(title, fontsize=18, y=.98)
    fig.text(.5, .945, f'{count:,} × {count:,} {unit} · original 32D dynamic states, before UMAP',
             ha='center', fontsize=12)
    description = ('Every row/column is one 1 s context; windows stay together by trial and then time.'
                   if unit == 'windows' else
                   'Every row/column is the mean dynamic state across the exported windows in one trial.')
    fig.text(.19, .035, description + '\n'
             'Trial labels apply from cue to trial end at each context endpoint; choice/outcome are retrospective.\n'
             f'Raw cosine similarity; no centering. Shared color scale: {color_min:.3f}–1.000; no values clipped.\n'
             'The diagonal is self-similarity. White lines separate conditions; black/white strip marks trials in the window view.',
             fontsize=9, linespacing=1.6)
    fig.savefig(output, dpi=dpi, facecolor='white')
    plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source).resolve(), Path(cfg.output).resolve()
    labels_path = source / 'dynamic_umap/task_coloring/coordinates_with_task_labels.csv'
    labels = pd.read_csv(labels_path)
    all_windows = pd.read_csv(source / 'dynamic_windows.csv')
    with np.load(source / 'cache/dynamic_states.npz') as cache:
        all_states = cache['states']
    if len(all_states) != len(all_windows):
        raise ValueError('Dynamic-state export does not match window metadata')
    selected = labels.session_key.eq(str(cfg.session)) & labels.choice.isin(['Left', 'Right'])
    selected &= labels.outcome.isin(['Rewarded', 'Omission']) & labels.trial_usable
    rows = labels.loc[selected].copy()
    if rows.empty or rows.source_row.duplicated().any():
        raise ValueError('No usable task windows, or duplicated source rows')
    pd.testing.assert_frame_equal(rows[all_windows.columns].reset_index(drop=True),
                                  all_windows.iloc[rows.source_row].reset_index(drop=True))
    rows['condition_id'] = [CONDITIONS.index((choice, outcome))
                            for choice, outcome in zip(rows.choice, rows.outcome)]
    rows['trial_key'] = rows.recording_id + ':' + rows.trial_index.astype(str)
    counts = rows.groupby('trial_key')[['choice', 'outcome']].nunique()
    if (counts > 1).any().any():
        raise ValueError('A trial has inconsistent task labels')
    rows = rows.sort_values(['condition_id', 'recording_id', 'trial_index', 'forecast_start_source_s']).reset_index(drop=True)
    rows.insert(0, 'matrix_row', np.arange(len(rows)))
    rows['trial_order'] = pd.factorize(rows.trial_key, sort=False)[0]
    states = all_states[rows.source_row.to_numpy()]
    window_similarity = cosine_similarity(states)

    trial_rows, trial_states = [], []
    for trial_order, group in rows.groupby('trial_order', sort=False):
        if not group.forecast_start_source_s.is_monotonic_increasing:
            raise ValueError('Within-trial windows are not chronological')
        first = group.iloc[0]
        trial_rows.append(dict(matrix_row=int(trial_order), trial_key=first.trial_key,
                               trial_index=int(first.trial_index), recording_id=first.recording_id,
                               choice=first.choice, outcome=first.outcome, condition_id=int(first.condition_id),
                               windows=len(group), session_time_fraction=group.session_time_fraction.mean(),
                               population_rate_hz=group.population_rate_hz.mean(),
                               first_window_source_s=group.context_start_source_s.min(),
                               last_window_end_source_s=group.forecast_start_source_s.max()))
        trial_states.append(states[group.index.to_numpy()].mean(axis=0))
    trials = pd.DataFrame(trial_rows)
    trial_similarity = cosine_similarity(np.asarray(trial_states))
    minimum = float(min(window_similarity.min(), trial_similarity.min()))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    rows.to_csv(output / 'window_order.csv', index=False)
    trials.to_csv(output / 'trial_order.csv', index=False)
    np.savez_compressed(output / 'cache/similarity_matrices.npz',
                        windows=window_similarity, trials=trial_similarity)
    title = f'{rows.animal.iloc[0]} · {rows.session.iloc[0][:10]} · dynamic-state similarity'
    for matrix, table, unit, filename in [
        (window_similarity, rows, 'windows', 'window_similarity.png'),
        (trial_similarity, trials, 'trials', 'trial_similarity.png'),
    ]:
        plot_matrix(matrix, table, output / filename, title=title, unit=unit,
                     color_min=minimum, dpi=int(cfg.dpi))
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(labels_sha256=sha256(labels_path), states_sha256=sha256(source / 'cache/dynamic_states.npz'),
                    similarity='cosine on original raw 32D states; no centering or UMAP; mean states for trial-level view',
                    condition_order=[list(condition) for condition in CONDITIONS],
                    within_group_order='recording, chronological trial, chronological context endpoint',
                    window_count=len(rows), trial_count=len(trials), color_min=minimum, color_max=1.)
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    page = ['<!doctype html><meta charset="utf-8"><title>Trial-grouped dynamic-state similarity</title>',
            '<style>body{font:16px/1.6 system-ui;max-width:1300px;margin:30px auto;padding:20px}img{max-width:100%}</style>',
            f'<h1>{escape(title)}</h1>',
            f'<p>{len(rows):,} windows from {len(trials):,} usable trials. Order: left rewarded, left omission, '
            'right rewarded, right omission. Trials remain chronological within each condition; windows remain '
            'chronological within each trial. Trials outside the existing quality filters and inter-trial windows are excluded.</p>',
            '<p>Similarity uses the original 32-dimensional dynamic states before UMAP. '
            'The window matrix preserves every selected state. The trial matrix compares the mean state of each trial, '
            'which averages over sampled trial times rather than aligning task phases. '
            'Both matrices show raw cosine similarity without centering, on the same full observed color range. '
            'The diagonal is self-similarity; apparent task blocks can also reflect firing rate or recording time.</p>',
            '<p><a href="window_order.csv">Window axis order and labels</a> · '
            '<a href="trial_order.csv">Trial axis order and labels</a> · '
            '<a href="cache/similarity_matrices.npz">Numerical matrices</a></p>',
            '<h2>Windows grouped by trial and condition</h2><a href="window_similarity.png"><img src="window_similarity.png"></a>',
            '<h2>One mean state per trial</h2><a href="trial_similarity.png"><img src="trial_similarity.png"></a>']
    (output / 'index.html').write_text('\n'.join(page))
    print(trials.groupby(['choice', 'outcome']).agg(trials=('trial_key', 'size'), windows=('windows', 'sum')).to_string())
    print(f'Cosine similarity range: {minimum:.6f} to 1.0')
    print(f'Completed: {output / "index.html"}')
