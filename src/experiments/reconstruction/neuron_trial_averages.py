"""Average decoder neuron–trial vectors before projecting neurons and outcome pairs."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.data.io import require_compute
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features, project
from src.experiments.reconstruction.latent_map_plots import STATIC_COLORS, plot_maps


def average_latents(joint, outcomes):
    """Return equal-trial means, with outcome rows ordered reward then omission."""
    outcomes = np.asarray(outcomes)
    if joint.ndim != 3 or outcomes.shape != (len(joint),) or not np.isfinite(joint).all():
        raise ValueError('Expected finite trial × neuron × feature vectors and one outcome per trial')
    if set(outcomes) != {'Reward', 'Omission'}:
        raise ValueError('Both reward and omission trials are required, with no other outcomes')
    overall = joint.mean(axis=0, dtype=np.float64).astype(np.float32)
    grouped = np.stack([joint[outcomes == outcome].mean(axis=0, dtype=np.float64)
                        for outcome in ('Reward', 'Omission')]).astype(np.float32)
    return overall, grouped


def outcome_differences(latents):
    """Subtract omission from reward by neuron identity, preserving vector magnitudes."""
    if latents.duplicated(['unit_id', 'outcome']).any() or set(latents.outcome) != {'Reward', 'Omission'}:
        raise ValueError('Require unique reward and omission vectors for each neuron')
    columns = [c for c in latents if c.startswith('latent_')]
    if not columns:
        raise ValueError('No latent dimensions found')
    indexed = latents.set_index(['outcome', 'unit_id'])
    reward = indexed.loc['Reward', columns].sort_index().astype(float)
    omission = indexed.loc['Omission', columns].sort_index().astype(float)
    if not reward.index.equals(omission.index):
        raise ValueError('Reward and omission neuron identities differ')
    if not np.isfinite(reward).all().all() or not np.isfinite(omission).all().all():
        raise ValueError('Outcome vectors must be finite')
    return (reward - omission).reset_index()


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    train_cfg = OmegaConf.create(checkpoint['config'])
    directory = source / 'recordings' / checkpoint['recording']
    trials, units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    if not trials.condition.isin(['left_reward', 'right_reward', 'left_omission', 'right_omission']).all():
        raise ValueError('Unknown trial condition')
    outcomes = np.where(trials.condition.str.endswith('_reward'), 'Reward', 'Omission')
    torch.set_num_threads(cfg.cpu_threads)
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    overall, grouped = average_latents(joint, outcomes)
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as cached:
        counts = cached['counts']
    if counts.shape[:2] != joint.shape[:2]:
        raise ValueError('Spike counts and neuron–trial latent identities disagree')
    rates = counts.sum(-1) / (train_cfg.data.response_stop_s - train_cfg.data.response_start_s)
    base = pd.DataFrame(dict(unit_id=units.id, cell_type=units.label, region=units.ccf_acronym))
    all_frame = base.assign(trials_averaged=len(trials), firing_rate_hz=rates.mean(0))
    outcome_frames = []
    for outcome in ('Reward', 'Omission'):
        selected = outcomes == outcome
        outcome_frames.append(base.assign(outcome=outcome, trials_averaged=int(selected.sum()),
                                         firing_rate_hz=rates[selected].mean(0)))
    outcome_frame = pd.concat(outcome_frames, ignore_index=True)
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    summaries = []
    maps = [('all_trials', overall, all_frame),
            ('by_outcome', grouped.reshape(-1, joint.shape[-1]), outcome_frame)]
    for name, values, frame in maps:
        print(f'{name}: {len(values)} averaged vectors × {values.shape[1]} features', flush=True)
        rows = np.arange(len(values))
        _, xy, variance = project(values, rows, rows, cfg, reduce_for_umap=True)
        frame['umap_1'], frame['umap_2'] = xy.T
        frame.to_csv(output / f'{name}_coordinates.csv', index=False)
        vectors = pd.DataFrame(values, columns=[f'latent_{i:03d}' for i in range(values.shape[1])])
        identifiers = ['unit_id'] + (['outcome'] if name == 'by_outcome' else [])
        pd.concat([frame[identifiers], vectors], axis=1).to_csv(output / f'{name}_latents.csv', index=False)
        summaries.append(dict(average=name, checkpoint_epoch=checkpoint['epoch'], neurons=len(units),
            points=len(frame), latent_dimensions=values.shape[1], pca_dimensions=len(variance),
            pca_retained_variance=float(variance.sum()), trials=len(trials),
            reward_trials=int((outcomes == 'Reward').sum()), omission_trials=int((outcomes == 'Omission').sum())))
        specs = STATIC_COLORS[:3]
        if name == 'by_outcome':
            specs = specs + [('outcome', 'Trial outcome', 'category')]
        title = ('Mean neuron–trial latent · 1 dot = 1 neuron · all trials' if name == 'all_trials'
                 else 'Mean neuron–trial latent · 2 dots per neuron · reward and omission')
        note = (f'{len(units)} neurons · {len(trials)} trials · Average 256D vectors before PCA → UMAP.'
                if name == 'all_trials' else
                f'{len(units)} neurons · {(outcomes == "Reward").sum()} reward / {(outcomes == "Omission").sum()} omission trials · Gray lines join the same neuron.')
        plot_maps(frame, 'static' if name == 'all_trials' else 'outcome', title, note, variance,
                  output, cfg, specs=specs, methods=('umap',), figure_title=title,
                  pair_column='unit_id' if name == 'by_outcome' else None)
        generated = output / ('static_umap.png' if name == 'all_trials' else 'outcome_umap.png')
        generated.rename(output / f'{name}_umap.png')
    pd.DataFrame(summaries).to_csv(output / 'projection_summary.csv', index=False)
    sections = ''.join(f'<h2>{label}</h2><a href="{name}_umap.png"><img src="{name}_umap.png" alt="{label}"></a>'
                       for name, label in [('all_trials', 'One average per neuron'),
                                           ('by_outcome', 'Reward and omission averages per neuron')])
    (output / 'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>Averaged neuron–trial latents</title><style>body{font:16px system-ui;max-width:1900px;'
        'margin:24px auto;padding:0 20px;line-height:1.5}img{width:100%}</style>'
        '<h1>Averaged neuron–trial latents</h1>'
        f'<p>Checkpoint {checkpoint["epoch"]} · {len(units)} neurons · {len(trials)} trials. '
        'Both figures average the original 256-dimensional decoder hidden vectors, before projection. '
        'Every trial has equal weight; training and validation trials are included. Left/right choices are pooled '
        'at their observed frequencies within each average. These are descriptive full-data maps.</p>'
        f'<p>Each figure fits its own {cfg.joint_pca_dimensions}-component PCA and UMAP '
        f'({cfg.umap.neighbors} neighbors, minimum distance {cfg.umap.min_dist}, seed {cfg.seed}). '
        'Reward and omission averages share one projection. Positions are not directly comparable between the two figures. '
        'Gray lines join reward and omission points for the same neuron. Rate colors show observed firing rates '
        'averaged over the same trial groups.</p>' + sections + '</html>')
    print(f'Completed: {output / "index.html"}', flush=True)


def plot_average_position(cfg, probe=False):
    """Color saved neuron averages by CCF or peak-site position along the probe."""
    source, output = Path(cfg.source), Path(cfg.output)
    frame = pd.read_csv(output / 'all_trials_coordinates.csv')
    recordings = pd.read_csv(source / 'recordings.csv')
    if len(recordings) != 1:
        raise ValueError('Neuron-average position maps require a single recording')
    units = pd.read_csv(source / 'recordings' / str(recordings.session.iloc[0]) / 'units.csv')
    fields = ['ccf_dv', 'ccf_ml', 'ccf_ap']
    specs = [(field, f'CCF {label} (µm)', 'continuous') for field, label in zip(
        fields, ['dorsal–ventral', 'medial–lateral', 'anterior–posterior'])]
    key, label = 'ccf', 'CCF position'
    description = 'Equal-trial averages of the 256D combined representations, including training and validation trials.'
    if probe:
        from src.data.recording import Recording, table
        if units.device_name.nunique() != 1:
            raise ValueError('Probe-position coloring requires neurons from one probe')
        with Recording(Path(recordings.source_path.iloc[0])) as recording:
            if recording.identity != recordings.source_identity.iloc[0]:
                raise ValueError('Recording identity differs from the model source')
            group = recording.file['electrodes']
            sites = table(group, len(group['source_id']))
        sites['channel'] = pd.to_numeric(sites.channel_name.str.extract(r'^(?:AP|CH)(\d+)$', expand=False), errors='coerce')
        sites = sites.loc[sites.channel.notna()].sort_values(['device_name', 'rel_y', 'channel'])
        sites['site_rank'] = sites.groupby('device_name').cumcount() + 1
        units = units.merge(sites[['device_name', 'channel', 'rel_y', 'site_rank']],
                            left_on=['device_name', 'resolved_peak_channel'], right_on=['device_name', 'channel'],
                            how='left', validate='many_to_one', sort=False)
        np.testing.assert_array_equal(units.tip_site_rank, units.site_rank)
        fields = ['rel_y']
        specs = [('rel_y', f'{units.device_name.iloc[0]} · peak-site position (µm)', 'continuous')]
        key, label = 'probe', 'Position along the probe'
        description += ' Colors use the peak electrode site’s longitudinal coordinate (rel_y), in µm from the stored probe-local origin.'
    anatomy = units[['id', *fields]].rename(columns={'id': 'unit_id'})
    if set(frame.unit_id) != set(anatomy.unit_id):
        raise ValueError('Neuron-average identities differ from the model population')
    colored = frame.merge(anatomy, on='unit_id', how='left', validate='one_to_one', sort=False)
    if not np.isfinite(colored[fields + ['umap_1', 'umap_2']]).all().all():
        raise ValueError('Missing or nonfinite anatomical or UMAP coordinates')
    np.testing.assert_array_equal(colored[['umap_1', 'umap_2']], frame[['umap_1', 'umap_2']])
    if colored.trials_averaged.nunique() != 1:
        raise ValueError('Neuron averages must use the same trial count')
    title = 'Mean combined neural trial representation · ' + label
    figure_title = (f'Neuron-average UMAP\n{len(colored)} neurons · 1 dot per neuron' if probe else
                    title + f'\n{len(colored)} neurons · 1 dot per neuron · Mean over {int(colored.trials_averaged.iloc[0])} trials before projection')
    plot_maps(colored, f'all_trials_{key}', title, None, None, output, cfg,
              specs=specs, methods=('umap',), outline_validation=False,
              figure_title=figure_title)
    marker = f'<section id="all-trials-{key}">'
    section = (marker + f'<h2>One average per neuron · {label}</h2>'
               f'<p>{description} '
               'The existing all-trial average UMAP coordinates are unchanged.</p>'
               f'<a href="all_trials_{key}_umap.png"><img src="all_trials_{key}_umap.png" alt="Neuron averages colored by {label}"></a></section>')
    page = output / 'index.html'
    html = page.read_text()
    if marker in html:
        start = html.index(marker)
        end = html.index('</section>', start) + len('</section>')
        html = html[:start] + section + html[end:]
    else:
        html = html.replace('</html>', section + '</html>')
    page.write_text(html)
    print(f'Saved {label} for {len(colored)} neuron averages: {output / f"all_trials_{key}_umap.png"}', flush=True)


def run_outcome_components(cfg):
    """Fit one multidimensional UMAP to outcome averages and plot every axis pair."""
    from itertools import combinations
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from sklearn.decomposition import PCA
    from umap import UMAP
    from src.experiments.reconstruction.latent_map_plots import PALETTES

    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    latents = pd.read_csv(source / 'by_outcome_latents.csv')
    metadata = pd.read_csv(source / 'by_outcome_coordinates.csv').drop(columns=['umap_1', 'umap_2'])
    frame = metadata.merge(latents, on=['unit_id', 'outcome'], validate='one_to_one', how='outer', indicator=True)
    if not frame['_merge'].eq('both').all():
        raise ValueError('Outcome metadata and latent identities disagree')
    frame = frame.drop(columns='_merge')
    groups = frame.groupby('unit_id')
    if (not groups.size().eq(2).all() or not groups.outcome.nunique().eq(2).all()
            or set(frame.outcome) != {'Reward', 'Omission'}):
        raise ValueError('Require one reward and one omission average for every neuron')
    columns = [c for c in latents if c.startswith('latent_')]
    values = frame[columns].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or not 2 <= cfg.umap.components < len(values) - 1:
        raise ValueError('Invalid latent values or UMAP component count')
    pca = PCA(n_components=cfg.pca_dimensions, svd_solver='randomized', random_state=cfg.seed)
    reduced = pca.fit_transform(values)
    reducer = UMAP(n_components=cfg.umap.components, n_neighbors=cfg.umap.neighbors,
        min_dist=cfg.umap.min_dist, n_epochs=cfg.umap.epochs, metric='euclidean',
        random_state=cfg.seed, transform_seed=cfg.seed, n_jobs=1)
    print(f'Fitting {cfg.umap.components}D UMAP to {len(values)} outcome averages', flush=True)
    coordinates = reducer.fit_transform(reduced)
    if not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite UMAP coordinates')
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    frame = frame.drop(columns=columns)
    coordinate_columns = [f'umap_{i + 1}' for i in range(cfg.umap.components)]
    frame[coordinate_columns] = coordinates
    frame.to_csv(output / 'coordinates.csv', index=False)
    summary = pd.read_csv(source / 'projection_summary.csv').set_index('average').loc['by_outcome']
    pd.DataFrame([dict(checkpoint_epoch=int(summary.checkpoint_epoch), neurons=frame.unit_id.nunique(),
        points=len(frame), latent_dimensions=values.shape[1], pca_dimensions=cfg.pca_dimensions,
        pca_retained_variance=float(pca.explained_variance_ratio_.sum()),
        umap_components=cfg.umap.components, reward_trials=int(summary.reward_trials),
        omission_trials=int(summary.omission_trials))]).to_csv(output / 'projection_summary.csv', index=False)
    pairs = list(combinations(range(cfg.umap.components), 2))
    plot_columns = min(5, len(pairs))
    plot_rows = (len(pairs) + plot_columns - 1) // plot_columns
    fig, axes = plt.subplots(plot_rows, plot_columns, figsize=(4.5 * plot_columns, 4.2 * plot_rows), squeeze=False)
    order = np.random.default_rng(cfg.seed).permutation(len(frame))
    colors = frame.outcome.map(PALETTES['outcome']).to_numpy()
    grouped_rows = list(frame.groupby('unit_id').indices.values())
    for ax, (i, j) in zip(axes.flat, pairs):
        segments = [coordinates[rows][:, [i, j]] for rows in grouped_rows]
        ax.add_collection(LineCollection(segments, colors='#777777', linewidths=.6, alpha=.3, zorder=0))
        ax.scatter(coordinates[order, i], coordinates[order, j], c=colors[order], s=17, alpha=.9, linewidths=0)
        ax.set(xlabel=f'UMAP {i + 1}', ylabel=f'UMAP {j + 1}', xticks=[], yticks=[])
        ax.set_title(f'Components {i + 1} × {j + 1}', fontsize=12)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes.flat[len(pairs):]:
        ax.set_visible(False)
    fig.suptitle(f'Reward and omission neuron–trial averages · {cfg.umap.components}D UMAP · all {len(pairs)} component pairs', fontsize=19, y=.985)
    handles = [Line2D([], [], marker='o', linestyle='', color=color, label=label, markersize=6)
               for label, color in PALETTES['outcome'].items()]
    handles.append(Line2D([], [], color='#999999', linewidth=.8, label='Same neuron'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .959), ncol=3, frameon=False)
    fig.text(.5, .012, f'{frame.unit_id.nunique()} neurons · {len(frame)} averages · '
             f'{int(summary.reward_trials)} reward / {int(summary.omission_trials)} omission trials · '
             f'256D means → {cfg.pca_dimensions} PCs → one {cfg.umap.components}D UMAP', ha='center', fontsize=11)
    fig.tight_layout(rect=(0, .035, 1, .918), h_pad=2, w_pad=2)
    filename = 'outcome_component_pairs.png'
    fig.savefig(output / filename, dpi=cfg.plot.dpi, facecolor='white')
    plt.close(fig)
    (output / 'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>Reward and omission · UMAP components</title><style>body{font:16px system-ui;max-width:2000px;'
        'margin:24px auto;padding:0 20px;line-height:1.5}img{width:100%}</style>'
        f'<h1>Reward and omission averages · {cfg.umap.components}D UMAP</h1>'
        f'<p>{frame.unit_id.nunique()} neurons, two points per neuron. All {len(pairs)} panels are coordinate pairs '
        f'from a single {cfg.umap.components}-dimensional fit. Green: reward; orange: omission; gray lines: same neuron. '
        f'Checkpoint {int(summary.checkpoint_epoch)}. The same saved 256D trial averages are reused; '
        f'PCA retains {cfg.pca_dimensions} components ({pca.explained_variance_ratio_.sum():.1%} variance). '
        f'UMAP uses {cfg.umap.neighbors} neighbors, minimum distance {cfg.umap.min_dist}, '
        f'{cfg.umap.epochs} epochs, and seed {cfg.seed}.</p>'
        '<p>All training and validation trials enter the descriptive averages. The six-dimensional UMAP is a new fit; '
        'its first two coordinates need not match the earlier two-dimensional UMAP. '
        f'<a href="{filename}">Open full-resolution figure</a> · <a href="coordinates.csv">Coordinates</a></p>'
        f'<a href="{filename}"><img src="{filename}" alt="All component pairs colored by outcome"></a></html>')
    print(f'Completed {len(pairs)} component pairs: {output / "index.html"}', flush=True)


def difference_metadata(source):
    metadata = pd.read_csv(source / 'by_outcome_coordinates.csv')[['unit_id', 'region', 'cell_type']].drop_duplicates()
    model_source = Path(OmegaConf.load(source / 'config.yaml').source)
    recordings = pd.read_csv(model_source / 'recordings.csv')
    if len(recordings) != 1:
        raise ValueError('Outcome-difference maps require a single recording')
    units = pd.read_csv(model_source / 'recordings' / str(recordings.session.iloc[0]) / 'units.csv')
    anatomy = units[['id', 'ccf_dv', 'ccf_ap', 'ccf_ml']].rename(columns={'id': 'unit_id'})
    metadata = metadata.merge(anatomy, on='unit_id', how='left', validate='one_to_one')
    if not np.isfinite(metadata[['ccf_dv', 'ccf_ap', 'ccf_ml']]).all().all():
        raise ValueError('Missing or nonfinite CCF coordinates')
    return metadata


def plot_outcome_difference_maps(frame, variance, output, cfg):
    import matplotlib.pyplot as plt
    from src.experiments.reconstruction.latent_map_plots import PALETTES

    colorings = [('region', 'Anatomical region', None),
                 ('ccf_dv', 'CCF dorsal–ventral', 'magma'),
                 ('ccf_ap', 'CCF anterior–posterior', 'cividis'),
                 ('ccf_ml', 'CCF medial–lateral', 'viridis')]
    fig, axes = plt.subplots(2, 4, figsize=(20, 10.5), constrained_layout=True)
    for row, method in enumerate(['UMAP', 'PCA']):
        names = ['umap_1', 'umap_2'] if method == 'UMAP' else ['pc_1', 'pc_2']
        coordinates = frame[names].to_numpy()
        for ax, (field, title, cmap) in zip(axes[row], colorings):
            if field == 'region':
                for region, color in PALETTES['region'].items():
                    selected = frame.region.eq(region).to_numpy()
                    ax.scatter(*coordinates[selected].T, c=color, s=35, alpha=.9, linewidths=0,
                               label=f'{region} (n={selected.sum()})')
                ax.legend(frameon=False)
            else:
                artist = ax.scatter(*coordinates.T, c=frame[field], cmap=cmap, s=35, alpha=.9, linewidths=0)
                bar = fig.colorbar(artist, ax=ax, location='bottom', fraction=.045, pad=.055, shrink=.85)
                bar.set_label('CCF coordinate (µm)')
            ax.set_title(f'{method} · {title}', fontsize=13)
            ax.set_xlabel('UMAP 1' if method == 'UMAP' else f'PC1 ({variance[0]:.1%})')
            ax.set_ylabel('UMAP 2' if method == 'UMAP' else f'PC2 ({variance[1]:.1%})')
            if method == 'UMAP':
                ax.set(xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Neuron outcome-difference vectors · reward − omission', fontsize=19)
    fig.supxlabel(f'{len(frame)} neurons · Same coordinates across colorings · Original 256D differences, without feature scaling or unit-length normalization', fontsize=11)
    fig.savefig(output / 'difference_umap_pca.png', dpi=cfg.plot.dpi, facecolor='white')
    plt.close(fig)


def run_outcome_differences(cfg):
    """Map reward-minus-omission vectors and quantify centered PCA variance."""
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from umap import UMAP
    from src.experiments.reconstruction.latent_map_plots import PALETTES

    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    differences = outcome_differences(pd.read_csv(source / 'by_outcome_latents.csv'))
    metadata = difference_metadata(source)
    frame = differences[['unit_id']].merge(metadata, on='unit_id', how='left', validate='one_to_one')
    if frame.region.isna().any() or not frame.region.isin(PALETTES['region']).all():
        raise ValueError('Missing or unknown neuron regions')
    values = differences.drop(columns='unit_id').to_numpy(float)
    if not 2 <= cfg.pca_components < min(values.shape):
        raise ValueError('Requested PCA count must be below the number of neurons and latent dimensions')
    pca = PCA(svd_solver='full')
    scores = pca.fit_transform(values)
    if not np.isfinite(pca.explained_variance_ratio_).all():
        raise ValueError('Outcome differences have no finite between-neuron variance')
    print(f'UMAP and centered PCA: {len(values)} reward-minus-omission vectors × {values.shape[1]} dimensions', flush=True)
    xy = UMAP(n_components=2, n_neighbors=cfg.umap.neighbors, min_dist=cfg.umap.min_dist,
        n_epochs=cfg.umap.epochs, metric='euclidean', random_state=cfg.seed,
        transform_seed=cfg.seed, n_jobs=1).fit_transform(values)
    if not np.isfinite(xy).all():
        raise ValueError('UMAP produced nonfinite coordinates')
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    differences.to_csv(output / 'difference_vectors.csv', index=False)
    frame['difference_norm'] = np.linalg.norm(values, axis=1)
    frame['umap_1'], frame['umap_2'] = xy.T
    for i in range(cfg.pca_components):
        frame[f'pc_{i + 1}'] = scores[:, i]
    frame.to_csv(output / 'coordinates.csv', index=False)
    variance = pca.explained_variance_ratio_[:cfg.pca_components]
    cumulative = np.cumsum(variance)
    table = pd.DataFrame(dict(component=np.arange(1, len(variance) + 1),
        explained_variance_ratio=variance, cumulative_explained_variance_ratio=cumulative))
    table.to_csv(output / 'pca_explained_variance.csv', index=False)
    plot_outcome_difference_maps(frame, variance, output, cfg)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    components = table.component.to_numpy()
    bars = axes[0].bar(components, variance * 100, color='#344e66')
    axes[0].bar_label(bars, labels=[f'{v:.1%}' for v in variance], padding=4, fontsize=9)
    axes[0].set(ylabel='Variance explained (%)', title='Individual PCs', ylim=(0, variance.max() * 120))
    axes[1].plot(components, cumulative * 100, 'o-', color='#7b3294')
    for component, value in zip(components, cumulative):
        axes[1].annotate(f'{value:.1%}', (component, value * 100), xytext=(0, 9),
                         textcoords='offset points', ha='center', fontsize=9)
    axes[1].set(ylabel='Cumulative variance explained (%)', title='Cumulative', ylim=(0, 108))
    for ax in axes:
        ax.set(xlabel='Principal component', xticks=components)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'First {len(variance)} PCs of reward − omission vectors', fontsize=17)
    fig.text(.5, .015, 'Centered PCA: variance describes differences between neurons after subtracting their mean outcome-shift vector.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .93))
    fig.savefig(output / 'pca_explained_variance.png', dpi=cfg.plot.dpi, facecolor='white')
    plt.close(fig)
    summary = pd.read_csv(source / 'projection_summary.csv').set_index('average').loc['by_outcome']
    display = table.copy()
    for column in ('explained_variance_ratio', 'cumulative_explained_variance_ratio'):
        display[column] = display[column].map(lambda v: f'{v:.2%}')
    display.columns = ['PC', 'Variance explained', 'Cumulative']
    (output / 'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>Reward-minus-omission latent differences</title><style>body{font:16px system-ui;max-width:1600px;'
        'margin:24px auto;padding:0 20px;line-height:1.5}img{width:100%}td,th{padding:5px 18px;text-align:right}</style>'
        '<h1>Reward − omission neuron–trial latent vectors</h1>'
        f'<p>One point per neuron: {len(frame)} neurons, {values.shape[1]} latent dimensions. '
        f'Checkpoint {int(summary.checkpoint_epoch)}; averages use {int(summary.reward_trials)} reward and '
        f'{int(summary.omission_trials)} omission trials, including training and validation trials. '
        'Each vector is the neuron’s reward-average latent minus its omission-average latent.</p>'
        '<p>UMAP fits the original differences directly using Euclidean distance. No feature scaling or unit-length '
        'normalization is applied. PCA uses full SVD and subtracts the mean difference vector across neurons. '
        'Its explained variance therefore measures heterogeneity in outcome shifts across neurons; it excludes '
        'the common mean shift. Percentages use all centered variance as the denominator.</p>'
        f'<p>UMAP: {cfg.umap.neighbors} neighbors, minimum distance {cfg.umap.min_dist}, '
        f'{cfg.umap.epochs} epochs, seed {cfg.seed}. First {len(variance)} PCs explain {cumulative[-1]:.2%}.</p>'
        '<p>Both projections show CP/ACB plus separate CCF dorsal–ventral, anterior–posterior, and medial–lateral colorings. '
        'CCF coordinates are in micrometers; point positions and color scales are shared across the corresponding views.</p>'
        '<a href="difference_umap_pca.png"><img src="difference_umap_pca.png" alt="UMAP and PCA colored by CP/ACB and three CCF coordinates"></a>'
        '<a href="pca_explained_variance.png"><img src="pca_explained_variance.png" alt="Individual and cumulative PCA variance"></a>'
        + display.to_html(index=False, border=0) + '<p><a href="difference_vectors.csv">Difference vectors</a> · '
        '<a href="coordinates.csv">Coordinates</a> · <a href="pca_explained_variance.csv">Variance table</a></p></html>')
    print(table.to_string(index=False), flush=True)
    print(f'Completed: {output / "index.html"}', flush=True)
