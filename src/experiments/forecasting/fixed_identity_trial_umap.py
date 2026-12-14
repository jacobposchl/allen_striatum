"""Refit population-state UMAPs after filtering to valid task-trial windows."""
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

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.forecasting.fixed_identity_task_umap import draw_map, legend_handles, plot_task_maps
from src.experiments.forecasting.fixed_identity_umap import scatter_map, add_colorbar


def plot_pooled_overview(frame, output, seed, excluded_dates=()):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), layout='constrained')
    for ax, color in zip(axes[0], ['choice', 'outcome']):
        draw_map(ax, frame, color, 'pooled', seed)
        ax.set_title('Trial choice' if color == 'choice' else 'Trial outcome', fontsize=15)
        ax.legend(handles=legend_handles(color, False), loc='upper center', bbox_to_anchor=(.5, -.04),
                  ncol=2, frameon=False)
    palette = dict(zip(frame.session_key.unique(), plt.get_cmap('tab10').colors))
    coordinates = frame[['pooled_umap_1', 'pooled_umap_2']].to_numpy()
    rate_norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=frame.population_rate_hz.max())
    scatter_map(axes[1, 0], frame, coordinates, 'session', rate_norm, seed, palette)
    axes[1, 0].set_title('Recording session', fontsize=15)
    handles = [Line2D([], [], marker='o', linestyle='', color=palette[key], markersize=5,
                      label=f'{part.animal.iloc[0]} · {part.session.iloc[0][:10]}')
               for key, part in frame.groupby('session_key', sort=False)]
    axes[1, 0].legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.04),
                      ncol=2, frameon=False, fontsize=8)
    artist = scatter_map(axes[1, 1], frame, coordinates, 'rate', rate_norm, seed)
    axes[1, 1].set_title('Population firing rate', fontsize=15)
    add_colorbar(fig, axes[1, 1], artist, 'rate')
    trials = frame[['recording_id', 'trial_index']].drop_duplicates().shape[0]
    exclusion_note = '\nExcluded session dates: ' + ', '.join(excluded_dates) if excluded_dates else ''
    fig.suptitle(f'Trial-only dynamic population states · fresh pooled UMAP\n'
                 f'{len(frame):,} states · {trials:,} represented trials · {frame.session_key.nunique()} sessions'
                 + exclusion_note, fontsize=18)
    fig.savefig(output / 'pooled_overview.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg):
    import umap
    source, maps = Path(cfg.source).resolve(), Path(cfg.output).resolve()
    labeled_path = maps / 'task_coloring/coordinates_with_task_labels.csv'
    labeled = pd.read_csv(labeled_path)
    excluded_dates = sorted(set(map(str, cfg.get('exclude_session_dates', []))))
    unknown = set(excluded_dates) - set(labeled.session.str[:10])
    if unknown:
        raise ValueError(f'Excluded session dates not found among labeled sessions: {sorted(unknown)}')
    suffix = '_excluding_' + '_'.join(excluded_dates) if excluded_dates else ''
    output = maps / ('trial_only' + suffix)
    keep = labeled.trial_usable & labeled.choice.isin(['Left', 'Right']) & labeled.outcome.isin(['Rewarded', 'Omission'])
    keep &= ~labeled.session.str[:10].isin(excluded_dates)
    frame = labeled.loc[keep].copy().reset_index(drop=True)
    if frame.empty:
        raise ValueError('No valid trial states remain after session filtering')
    original = pd.read_csv(source / 'dynamic_windows.csv')
    saved = OmegaConf.load(maps / 'config.yaml')
    if (sha256(source / 'dynamic_windows.csv') != saved.source_windows_sha256
            or sha256(source / 'cache/dynamic_states.npz') != saved.source_states_sha256):
        raise ValueError('The source dynamic-state export changed since the original UMAP')
    pd.testing.assert_frame_equal(frame[original.columns], original.iloc[frame.source_row].reset_index(drop=True))
    with np.load(source / 'cache/dynamic_states.npz') as data:
        states = data['states'][frame.source_row.to_numpy()]
    if not np.isfinite(states).all() or frame.source_row.duplicated().any():
        raise ValueError('Nonfinite or duplicated trial states')
    if frame.groupby('session_key').size().min() <= cfg.umap.neighbors:
        raise ValueError('Too few valid trial states for the requested UMAP neighborhood')
    training = OmegaConf.load(source / 'config.yaml')
    coverage = []
    for key, part in frame.groupby('recording_id', sort=False):
        with Recording(Path(training.recording_root) / f'{key}.h5') as recording:
            trials, _ = audit_trials(recording)
            valid = trials[trials.usable & trials.animal_response.isin([0, 1]) & trials.rewarded.isin([0, 1])]
            if not set(part.trial_index).issubset(valid.stored_trial_index):
                raise ValueError('Saved trial labels disagree with the current task audit')
            raw = recording.trials.iloc[part.trial_index.to_numpy()]
            times = part.forecast_start_source_s.to_numpy()
            if not ((times >= raw.goCue_start_time.to_numpy()) & (times < raw.stop_time.to_numpy())).all():
                raise ValueError('Trial states fall outside their cue-to-end intervals')
            missing = sorted(set(valid.stored_trial_index) - set(part.trial_index))
            coverage.append(dict(recording_id=key, session=part.session.iloc[0], animal=part.animal.iloc[0],
                                 states=len(part), usable_trials=len(valid), represented_trials=part.trial_index.nunique(),
                                 missing_trial_indices=','.join(map(str, missing))))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'per_session').mkdir()
    options = dict(n_neighbors=int(cfg.umap.neighbors), min_dist=float(cfg.umap.min_dist),
                   metric=cfg.umap.metric, random_state=int(cfg.seed), n_jobs=1)
    print(f'Fitting trial-only pooled UMAP: {len(frame):,} states', flush=True)
    frame[['pooled_umap_1', 'pooled_umap_2']] = umap.UMAP(**options).fit_transform(states)
    for key, part in frame.groupby('session_key', sort=False):
        print(f'Fitting trial-only session UMAP: {key}, {len(part):,} states', flush=True)
        frame.loc[part.index, ['session_umap_1', 'session_umap_2']] = umap.UMAP(**options).fit_transform(states[part.index])
    columns = ['pooled_umap_1', 'pooled_umap_2', 'session_umap_1', 'session_umap_2']
    if not np.isfinite(frame[columns]).all().all():
        raise ValueError('Nonfinite trial-only UMAP coordinates')
    frame.to_csv(output / 'coordinates.csv', index=False)
    pd.DataFrame(coverage).to_csv(output / 'trial_coverage.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_label_table_sha256=sha256(labeled_path),
                    source_states_sha256=saved.source_states_sha256, umap_version=umap.__version__,
                    preprocessing='none; original 32D dynamic states; no trial averaging',
                    selection='usable left/right rewarded/omission trial; cue <= context endpoint < trial end',
                    fit_scope='fresh pooled and independent per-session fits; all retained train/probe/test states',
                    states=len(frame), represented_trials=frame[['recording_id', 'trial_index']].drop_duplicates().shape[0])
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    links = plot_task_maps(frame, output, int(cfg.seed), trial_only=True)
    plot_pooled_overview(frame, output, int(cfg.seed), excluded_dates)
    missing = [(row['session'][:10], row['missing_trial_indices']) for row in coverage if row['missing_trial_indices']]
    page = ['<!doctype html><meta charset="utf-8"><title>Trial-only population-state UMAP</title>',
            '<style>body{font:16px/1.6 system-ui;max-width:1500px;margin:30px auto;padding:20px}'
            'img{max-width:100%}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}</style>',
            '<h1>Trial-only dynamic population states</h1>',
            f'<p>{len(frame):,} states representing {settings["represented_trials"]:,} trials across '
            f'{frame.session_key.nunique()} sessions. All between-trial windows and invalid/no-response trials '
            'were removed before fitting new pooled and per-session UMAPs. Each point is a shared population state, '
            'not a neuron-specific embedding or a trial average.</p>',
            f'<p>Explicitly excluded session dates: {escape(", ".join(excluded_dates)) if excluded_dates else "none"}. '
            'Exclusions were applied before fitting UMAP.</p>',
            f'<p>Original 32D states; {escape(str(cfg.umap.metric))} distance; {cfg.umap.neighbors} neighbors; '
            f'minimum distance {cfg.umap.min_dist}; seed {cfg.seed}. No labels enter the UMAP fit. '
            'The pooled panels share one coordinate system; session panels are independently fitted.</p>',
            '<p>Trial membership is assigned at the end of each 1 s context using [cue, trial end). '
            'A context ending shortly after the cue can include pre-cue activity. Colors describe the eventual '
            'trial choice/outcome retrospectively. All retained training, probe, and test states are shown descriptively.</p>',
            f'<p>Usable trials without a saved window on the export grid (zero-based trial indices): '
            f'{escape(str(missing)) if missing else "none"}. The other 16 sessions have no task tables.</p>',
            '<p>This examines population-state structure during trials. It does not yet test whether these states '
            'explain within-neuron changes in NuCLR embeddings or improve CP/ACB classification.</p>',
            '<p><a href="coordinates.csv">Coordinates and labels</a> · <a href="trial_coverage.csv">Trial coverage</a> · '
            '<a href="../task_coloring/index.html">Original full-period UMAPs</a></p>',
            '<h2>All trial states pooled</h2><a href="pooled_overview.png"><img src="pooled_overview.png"></a>',
            '<h2>Separate sessions: choice</h2><a href="per_session_choice.png"><img src="per_session_choice.png"></a>',
            '<h2>Separate sessions: outcome</h2><a href="per_session_outcome.png"><img src="per_session_outcome.png"></a>']
    for key in frame.session_key.unique():
        group = [link for link in links if link[0] == key]
        page.append(f'<h2>{escape(group[0][2])}</h2><div class="pair">')
        for _, color, _, relative in group:
            page.append(f'<a href="{relative}"><img loading="lazy" alt="{color}" src="{relative}"></a>')
        page.append('</div>')
    (output / 'index.html').write_text('\n'.join(page))
    print(pd.DataFrame(coverage).to_string(index=False), flush=True)
    print(f'Completed: {output / "index.html"}', flush=True)
