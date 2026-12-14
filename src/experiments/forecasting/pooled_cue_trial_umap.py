"""One shared UMAP of pre/post-cue dynamic states across eligible recording sessions."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording
from src.experiments.forecasting.cue_trial import TARGET_LABELS, cue_counts, encode_trials, trial_table
from src.experiments.forecasting.data import ForecastRecording
from src.models.population_forecast import PopulationForecastNuCLR


def plot_maps(table, summary, output, seed, title_prefix=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    titles = dict(choice='Left versus right choice', reward='Rewarded versus unrewarded',
                  choice_reward='Choice × reward: four labels')
    palettes = dict(choice=['#246db4', '#e07b27'], reward=['#a74f95', '#248c69'],
                    choice_reward=['#246db4', '#81b9e2', '#e07b27', '#efbd86'])
    points = table.iloc[np.random.default_rng(seed).permutation(len(table))]
    session_note = ' · '.join(f'{pd.Timestamp(row.session[:10]).strftime("%b %d, %Y")}: {row.trials}'
                              for row in summary.itertuples())

    def draw(axis, target):
        axis.scatter(points.umap_1, points.umap_2, c=np.asarray(palettes[target])[points[target].to_numpy(int)],
                     s=16, alpha=.8, linewidths=.15, edgecolors='white', rasterized=True)
        axis.set(title=titles[target], xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal', xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set_visible(False)
        handles = [Line2D([], [], marker='o', linestyle='', markersize=6, color=color,
                          label=f'{label} ({table[target].eq(i).sum()})')
                   for i, (color, label) in enumerate(zip(palettes[target], TARGET_LABELS[target]))]
        axis.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.05), frameon=False, ncol=2, fontsize=9)

    fig, axes = plt.subplots(1, 3, figsize=(18, 7.5))
    fig.subplots_adjust(left=.035, right=.99, top=.83, bottom=.25, wspace=.2)
    for axis, target in zip(axes, TARGET_LABELS):
        draw(axis, target)
    session_title = (f'{pd.Timestamp(summary.session.iloc[0][:10]).strftime("%B %d")} · {len(table):,} cue-centered trials'
                     if len(summary) == 1 else f'{summary.session.nunique()} sessions pooled · {len(table):,} cue-centered trials')
    fig.suptitle((title_prefix + '\n' if title_prefix else '') + session_title, fontsize=19, y=.98)
    fit_scope = 'within this session' if len(summary) == 1 else 'across sessions'
    scope_note = ('Separate session-specific fit.' if len(summary) == 1 else
                  'April 8 excluded; April 9 included. Session/animal differences may also organize the map.')
    fig.text(.5, .065, f'{session_note}\n'
             'One point per trial: concatenated 32D pre-cue + 32D post-cue states (−1 to +1 s).\n'
             f'One label-free UMAP fit {fit_scope}; same coordinates in all panels. Confirmed CP/ACB, single + multi-units.\n'
             f'{scope_note}',
             ha='center', fontsize=10, color='#454b52', linespacing=1.5)
    fig.savefig(output / 'pooled_cue_trial_umap_panels.png', dpi=200, facecolor='white')
    plt.close(fig)
    for target in TARGET_LABELS:
        fig, axis = plt.subplots(figsize=(8, 8.5))
        fig.subplots_adjust(left=.08, right=.95, top=.86, bottom=.23)
        draw(axis, target)
        fig.suptitle((title_prefix + '\n' if title_prefix else '') + session_title, fontsize=15, y=.96)
        fig.text(.5, .035, 'One shared UMAP of 64D pre/post-cue states.\n'
                 f'Confirmed CP/ACB single + multi-units. {scope_note}', ha='center', fontsize=10)
        fig.savefig(output / f'pooled_cue_trial_umap_{target}.png', dpi=200, facecolor='white')
        plt.close(fig)



def plot_identity(source):
    """Recolor saved coordinates and tabulate the two groups across the largest horizontal gap."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output = Path(source)
    table = pd.read_csv(output / 'coordinates.csv', dtype={'animal': str})
    settings = OmegaConf.load(output / 'config.yaml')
    required = ['trial_key', 'recording_id', 'session', 'animal', 'umap_1', 'umap_2']
    if not set(required).issubset(table.columns) or table.trial_key.duplicated().any():
        raise ValueError('Missing or duplicated trial identities')
    if not np.isfinite(table[['umap_1', 'umap_2']]).all().all():
        raise ValueError('Nonfinite saved UMAP coordinates')
    points = table.iloc[np.random.default_rng(settings.seed).permutation(len(table))]
    sessions = sorted(table.session.unique())
    animals = sorted(table.animal.unique())
    palettes = {'session': dict(zip(sessions, ['#0072B2', '#D55E00', '#009E73', '#CC79A7'])),
                'animal': dict(zip(animals, ['#0072B2', '#D55E00']))}
    if len(sessions) > 4 or len(animals) > 2:
        raise ValueError('Extend the palette for this larger cohort')
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.subplots_adjust(left=.045, right=.98, top=.86, bottom=.25, wspace=.17)
    for axis, column in zip(axes, ['session', 'animal']):
        axis.scatter(points.umap_1, points.umap_2, c=points[column].map(palettes[column]),
                     s=18, alpha=.85, edgecolors='white', linewidths=.15)
        axis.set(title='Recording session' if column == 'session' else 'Animal',
                 xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal', xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set_visible(False)
        handles = []
        for value, color in palettes[column].items():
            selected = table.loc[table[column].eq(value)]
            label = (pd.Timestamp(value[:10]).strftime('%b %d, %Y') + f' · animal {selected.animal.iloc[0]}'
                     if column == 'session' else f'Animal {value}')
            handles.append(Line2D([], [], marker='o', linestyle='', color=color, markersize=6,
                                  label=f'{label} ({len(selected)})'))
        axis.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.06), frameon=False,
                    ncol=1 if column == 'session' else 2, fontsize=9)
    fig.suptitle(f'{len(table):,} trial points · same pooled UMAP, colored by session and animal', fontsize=17, y=.96)
    fig.text(.5, .025, 'Exact coordinates from the choice/reward panels; no new UMAP fit.\n'
             'Each point combines 1 s before and 1 s after the cue; confirmed CP/ACB single + multi-units.',
             ha='center', fontsize=10, color='#454b52', linespacing=1.5)
    fig.savefig(output / 'pooled_cue_trial_umap_session_animal.png', dpi=200, facecolor='white')
    plt.close(fig)

    positions = np.sort(table.umap_1.to_numpy())
    gap = int(np.argmax(np.diff(positions)))
    threshold = float((positions[gap] + positions[gap + 1]) / 2)
    table['map_group'] = np.where(table.umap_1 < threshold, 'left_map_group', 'right_map_group')
    counts = table.groupby(['recording_id', 'animal', 'session', 'map_group']).size().unstack(fill_value=0).reset_index()
    counts['horizontal_split_umap_1'] = threshold
    counts.to_csv(output / 'session_animal_group_counts.csv', index=False)
    print('Groups divided at the largest horizontal gap in the displayed map; this is not a behavioral choice label.')
    print(counts[['animal', 'session', 'left_map_group', 'right_map_group']].to_string(index=False))
    print(f'Saved session/animal recoloring: {output}', flush=True)


def run(cfg):
    require_compute()
    if min(cfg.batch_size, cfg.cpu_threads, cfg.seconds_each_side) <= 0:
        raise ValueError('Positive batch size, thread count, and window size required')
    torch.set_num_threads(cfg.cpu_threads)
    checkpoint = Path(cfg.checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    training = OmegaConf.create(saved['config'])
    if set(training.regions) != {'CP', 'ACB'} or set(training.sorting) != {'sua', 'mua'}:
        raise ValueError('Expected the confirmed CP/ACB, single- and multi-unit checkpoint')
    if not np.isclose(cfg.seconds_each_side, training.model.time_bins * training.bin_size_s):
        raise ValueError('Each half-window must equal the trained encoder context')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device)
    model.load_state_dict(saved['model'], strict=True)
    tables, features, summaries, sources = [], [], [], {}
    excluded = set(cfg.exclude_session_dates) | set(training.get('exclude_session_dates', []))
    for recording_id, expected in saved['recordings'].items():
        # Check the recorded date before doing spike binning; selection follows checkpoint provenance.
        with Recording(Path(training.recording_root) / f'{recording_id}.h5') as source:
            if source.info['session'][:10] in excluded:
                continue
        data = ForecastRecording(training, recording_id)
        if (data.source_identity != expected['source_identity'] or
                data.units.source_unit_row.to_list() != expected['source_unit_rows']):
            raise ValueError(f'Recording/unit selection differs from training: {recording_id}')
        table = trial_table(data, cfg.seconds_each_side)
        for key in ['animal', 'session', 'recording']:
            table[key] = data.info[key]
        table['recording_id'] = recording_id
        table['trial_key'] = recording_id + ':' + table.stored_trial_index.astype(str)
        print(f'{data.info["session"]}: encoding {len(table)} trials with {len(data.units)} CP/ACB units', flush=True)
        with Recording(data.info['recording_h5']) as source:
            counts = cue_counts(source, data.units, table.goCue_start_time.to_numpy(),
                                data.context_bins, data.bin_size)
        features.append(encode_trials(model, counts, cfg.batch_size, cfg.device))
        tables.append(table)
        summaries.append(dict(recording_id=recording_id, animal=data.info['animal'], session=data.info['session'],
                              units=len(data.units), single_units=int(data.units.decoder_label.eq('sua').sum()),
                              multi_units=int(data.units.decoder_label.eq('mua').sum()), trials=len(table),
                              left=int(table.choice.eq(0).sum()), right=int(table.choice.eq(1).sum()),
                              rewarded=int(table.reward.eq(1).sum()), unrewarded=int(table.reward.eq(0).sum())))
        sources[recording_id] = expected
        del data, counts
    if not tables:
        raise ValueError('No eligible sessions in checkpoint')
    table = pd.concat(tables, ignore_index=True)
    dynamic = np.concatenate(features)
    summary = pd.DataFrame(summaries)
    if table.trial_key.duplicated().any() or dynamic.shape != (len(table), 2 * training.model.forecast_state_dim):
        raise ValueError('Invalid pooled trial identity or feature shape')
    np.save(output / 'cache/dynamic_latents.npy', dynamic)
    summary.to_csv(output / 'session_summary.csv', index=False)
    del model, features
    import umap
    print(f'Fitting one label-free UMAP across {len(table)} trials from {len(summary)} sessions...', flush=True)
    coordinates = umap.UMAP(n_neighbors=int(cfg.umap.neighbors), min_dist=float(cfg.umap.min_dist),
                            metric=cfg.umap.metric, random_state=int(cfg.seed), n_jobs=1).fit_transform(dynamic)
    if coordinates.shape != (len(table), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid UMAP coordinates')
    table['umap_1'], table['umap_2'] = coordinates.T
    table.to_csv(output / 'coordinates.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(checkpoint_epoch=saved['epoch'], checkpoint_sha256=sha256(checkpoint),
                    sources=sources, label_mapping=TARGET_LABELS, trial_points=len(table), sessions=len(summary),
                    animals=int(summary.animal.nunique()), dimensions=dynamic.shape[1], umap_version=umap.__version__,
                    feature_definition='Concatenated exact-cue states [-1,0) and [0,1) seconds; all selected units per session',
                    scope='All eligible trials in all included checkpoint recordings; includes encoder-training trials. No trial labels used to fit UMAP.',
                    preprocessing=f'Raw 64D states with {cfg.umap.metric} distance; no session centering, alignment, or subsampling.',
                    interpretation='Descriptive pooled map; session/animal differences may contribute. Four joint labels do not establish a statistical interaction.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    plot_maps(table, summary, output, cfg.seed, cfg.get('title_prefix'))
    print(summary.to_string(index=False), flush=True)
    print(f'Saved pooled trial UMAP: {output}', flush=True)
