"""Recording-mean neuron embeddings from a shared frozen NuCLR encoder."""
from pathlib import Path
import html

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.common.analysis import sha256
from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.models.population_forecast import PopulationForecastNuCLR


def window_starts(intervals, duration):
    pieces = [low + np.arange(int(np.floor((high - low) / duration))) * duration
              for low, high in intervals if high - low >= duration]
    return np.concatenate(pieces) if pieces else np.empty(0)


@torch.inference_mode()
def encode_recording(recording, units, starts, model, bin_size, cfg):
    """Mean the trained pooled embedding over windows with spikes in that unit."""
    edges = starts[:, None] + np.arange(model.time_bins + 1) * bin_size
    counts = np.empty((len(starts), len(units), model.time_bins), dtype=np.uint16)
    for j, unit in enumerate(units.itertuples()):
        spikes = recording.spikes(int(unit.source_unit_row), edges[0, 0], edges[-1, -1])
        values = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1)
        if values.max(initial=0) > np.iinfo(np.uint16).max:
            raise ValueError(f'Spike count overflow: {recording.path}, unit {unit.id}')
        counts[:, j] = values
    sums = torch.zeros((len(units), model.dim), dtype=torch.float64, device=cfg.device)
    support = torch.zeros(len(units), dtype=torch.int64, device=cfg.device)
    spike_totals = counts.sum(axis=(0, 2), dtype=np.int64)
    for start in range(0, len(starts), cfg.batch_size):
        batch = torch.as_tensor(counts[start:start + cfg.batch_size], dtype=torch.float32,
                                device=cfg.device)
        active = batch.sum(-1) > 0
        # Keep all selected units in population attention, including silent units.
        embedding = model(batch).embedding
        sums += (embedding.double() * active[..., None]).sum(0)
        support += active.sum(0)
    support = support.cpu().numpy()
    means = sums.cpu().numpy() / np.maximum(support[:, None], 1)
    if not np.isfinite(means).all():
        raise ValueError(f'Nonfinite pooled embeddings: {recording.path}')
    return means.astype(np.float32), support, spike_totals


def extract_recordings(cfg, saved, model, checkpoint_hash):
    output = resolve(cfg.output)
    bin_size = float(saved['config']['bin_size_s'])
    duration = model.time_bins * bin_size
    tables, vectors, inventory = [], [], []
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise FileNotFoundError(cfg.recording_root)
    for path in paths:
        with Recording(path) as recording:
            units = recording.units
            units = units.loc[units.decoder_label.isin(cfg.sorting)].copy().reset_index(drop=True)
            row = dict(recording_id=path.stem, animal=recording.info['animal'],
                       session=recording.info['session'], selected_units=len(units),
                       training_recording=path.stem in saved['recordings'])
            if units.empty:
                inventory.append(dict(row, status='excluded', reason='no selected non-noise units'))
                continue
            try:
                intervals = recording.intervals(cfg.domain, buffer_s=cfg.buffer_s)
            except ValueError as error:
                if 'established' not in str(error):
                    raise
                inventory.append(dict(row, status='excluded', reason=str(error)))
                continue
            starts = window_starts(intervals, duration)
            if not len(starts):
                inventory.append(dict(row, status='excluded', reason='no complete pre-opto window'))
                continue
            cache = output / 'cache' / path.stem
            cache.mkdir(parents=True, exist_ok=True)
            signature = dict(checkpoint_sha256=checkpoint_hash, source_identity=recording.identity,
                             source_unit_rows=units.source_unit_row.astype(int).tolist(),
                             domain=str(cfg.domain), buffer_s=float(cfg.buffer_s), bin_size_s=bin_size,
                             intervals=intervals.tolist(), windows=len(starts),
                             pooling='mean trained pre-projector embedding over active complete nonoverlapping windows',
                             inference_population='all selected non-noise units in this recording')
            if (cache / 'embeddings.npz').exists():
                previous = OmegaConf.to_container(OmegaConf.load(cache / 'extraction.yaml'))
                if previous != signature:
                    raise ValueError(f'Cached extraction differs: {cache}')
                with np.load(cache / 'embeddings.npz') as data:
                    np.testing.assert_array_equal(data['source_unit_row'], units.source_unit_row)
                    means, support, totals = data['embeddings'], data['active_windows'], data['spikes']
            else:
                print(f'{path.stem}: {len(units)} units, {len(starts):,} complete windows', flush=True)
                means, support, totals = encode_recording(recording, units, starts, model, bin_size, cfg)
                np.savez_compressed(cache / 'embeddings.npz', embeddings=means, active_windows=support,
                                    spikes=totals, source_unit_row=units.source_unit_row.to_numpy())
                OmegaConf.save(OmegaConf.create(signature), cache / 'extraction.yaml')
                pd.DataFrame({'start_source_s': starts, 'stop_source_s': starts + duration}).to_csv(
                    cache / 'windows.csv', index=False)
            units['recording_id'] = path.stem
            units['region'] = units.ccf_acronym.fillna('Region unavailable').replace(
                {'': 'Region unavailable', 'unknown': 'Region unavailable', 'Unassigned': 'Region unavailable'})
            units['active_windows'] = support
            units['pooled_windows'] = len(starts)
            units['sampled_spikes'] = totals
            units['window_rate_hz'] = totals / (len(starts) * duration)
            units['training_recording'] = row['training_recording']
            training_rows = saved['recordings'].get(path.stem, {}).get('source_unit_rows', [])
            units['training_unit'] = units.source_unit_row.isin(training_rows)
            valid = support > 0
            if np.any(np.linalg.norm(means[valid], axis=1) == 0):
                raise ValueError(f'Zero-norm embedding: {path}')
            units['included_in_umap'] = valid
            columns = ['global_unit_id', 'unit_id', 'source_unit_row', 'animal', 'session', 'recording',
                       'recording_id', 'region', 'label', 'decoder_label', 'active_windows', 'pooled_windows',
                       'sampled_spikes', 'window_rate_hz', 'training_recording', 'training_unit', 'included_in_umap']
            units[columns].to_csv(cache / 'units.csv', index=False)
            tables.append(units.loc[valid, columns])
            vectors.append(means[valid])
            inventory.append(dict(row, status='included', reason='', plotted_units=int(valid.sum()),
                                  zero_activity_units=int((~valid).sum()), windows=len(starts),
                                  region_labeled_units=int((valid & units.region.ne('Region unavailable')).sum()),
                                  pooled_duration_s=len(starts) * duration))
    pd.DataFrame(inventory).to_csv(output / 'recording_inventory.csv', index=False)
    if not tables:
        raise ValueError('No recordings have usable windows and units')
    frame = pd.concat(tables, ignore_index=True)
    if frame.global_unit_id.duplicated().any():
        raise ValueError('A recorded unit occurs more than once')
    return frame, np.concatenate(vectors), pd.DataFrame(inventory)


def region_palette(frame):
    import matplotlib.pyplot as plt
    regions = sorted(set(frame.region) - {'CP', 'ACB', 'Region unavailable'})
    colors = list(plt.get_cmap('tab20b').colors) + list(plt.get_cmap('tab20c').colors)
    if len(regions) > len(colors):
        raise ValueError('Extend region colors for this cohort')
    return {'CP': '#2575b5', 'ACB': '#e88b29', 'Region unavailable': '#c7ccd3',
            **dict(zip(regions, colors))}


def draw_regions(axis, frame, palette, seed):
    points = frame.iloc[np.random.default_rng(seed).permutation(len(frame))]
    unknown = points.region.eq('Region unavailable')
    axis.scatter(points.loc[unknown, 'umap_1'], points.loc[unknown, 'umap_2'],
                 c=palette['Region unavailable'], s=7, alpha=.35, linewidths=0)
    axis.scatter(points.loc[~unknown, 'umap_1'], points.loc[~unknown, 'umap_2'],
                 c=points.loc[~unknown, 'region'].map(palette), s=13, alpha=.85, linewidths=0)
    axis.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[], aspect='equal')
    axis.spines[['top', 'right']].set_visible(False)


def plot_region_groups(frame, cfg, filename):
    """Show the target anatomical comparisons without refitting the UMAP."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    known = frame.region.ne('Region unavailable')
    for ax, target in zip(axes, [('CP',), ('ACB',), ('CP', 'ACB')]):
        masks = [~known, known & ~frame.region.isin(target), frame.region.isin(target)]
        labels = ['Region unavailable', 'Other labeled regions', ' + '.join(target)]
        colors = ['#dedede', '#828a94', '#2575b5' if target == ('CP',) else '#e88b29' if target == ('ACB',) else '#7251a1']
        handles = []
        for mask, label, color in zip(masks, labels, colors):
            ax.scatter(frame.loc[mask, 'umap_1'], frame.loc[mask, 'umap_2'],
                       c=color, s=9, alpha=.7, linewidths=0)
            if mask.any():
                handles.append(Line2D([], [], marker='o', linestyle='', color=color,
                                      label=f'{label} ({mask.sum():,})'))
        ax.set(title=' + '.join(target) + ' versus other labeled regions',
               xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[], aspect='equal')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.07), frameon=False, fontsize=9)
    fig.suptitle(f'{len(frame):,} recorded units · same coordinates in all three panels', fontsize=17)
    fig.subplots_adjust(left=.04, right=.98, top=.87, bottom=.22, wspace=.20)
    fig.savefig(resolve(cfg.output) / filename, dpi=170, facecolor='white')
    plt.close(fig)


def plot_annotated_pool(frame, values, cfg):
    """Compare anatomy and recording labels on a map of anatomically labeled units."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from umap import UMAP

    output = resolve(cfg.output)
    selected = frame.region.ne('Region unavailable').to_numpy()
    known = frame.loc[selected].copy()
    coordinates = UMAP(n_neighbors=min(cfg.neighbors, len(known) - 1), min_dist=cfg.min_dist,
                       metric='cosine', random_state=cfg.seed, n_jobs=1).fit_transform(values[selected])
    known[['umap_1', 'umap_2']] = coordinates
    known.to_csv(output / 'anatomy_pooled_coordinates.csv', index=False)
    plot_region_groups(known, cfg, 'anatomy_cp_acb_comparison.png')
    palette = region_palette(frame)
    fig, axes = plt.subplots(1, 2, figsize=(19, 10))
    draw_regions(axes[0], known, palette, cfg.seed)
    axes[0].set_title('Anatomical region', fontsize=16)
    sessions = known.recording_id.drop_duplicates().tolist()
    session_colors = dict(zip(sessions, plt.get_cmap('tab10').colors))
    points = known.iloc[np.random.default_rng(cfg.seed).permutation(len(known))]
    axes[1].scatter(points.umap_1, points.umap_2, c=points.recording_id.map(session_colors),
                    s=13, alpha=.8, linewidths=0)
    axes[1].set(title='Recording · same coordinates', xlabel='UMAP 1', ylabel='UMAP 2',
                aspect='equal', xticks=[], yticks=[])
    axes[1].spines[['top', 'right']].set_visible(False)
    counts = known.region.value_counts()
    handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=6,
                      label=f'{region} ({counts[region]})') for region, color in palette.items() if region in counts]
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(.995, .51), frameon=False, fontsize=9)
    session_handles = []
    for recording, group in known.groupby('recording_id', sort=False):
        row = group.iloc[0]
        session_handles.append(Line2D([], [], marker='o', linestyle='', color=session_colors[recording],
                                     label=f'{row.session[:10]} · {row.animal} ({len(group)})'))
    axes[1].legend(handles=session_handles, loc='upper center', bbox_to_anchor=(.5, -.06),
                   frameon=False, fontsize=10)
    fig.subplots_adjust(left=.04, right=.83, top=.84, bottom=.22, wspace=.22)
    fig.suptitle(f'Anatomically labeled recordings pooled · {len(known):,} units from {len(sessions)} recordings\n'
                 'One point per recorded unit · average embedding across the recording', fontsize=20)
    fig.text(.04, .035, 'Separate UMAP fitted to units with recorded anatomy; other recordings are shown in the all-recording map.\n'
             f'{cfg.encoder_description}. Same coordinates in both panels; labels are applied after fitting.',
             fontsize=11, linespacing=1.5)
    fig.savefig(output / 'anatomy_pooled_region_recording.png', dpi=180, facecolor='white')
    plt.close(fig)


def plot_anatomy_sessions(frame, cfg):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output = resolve(cfg.output)
    palette = region_palette(frame)
    known = [pd.read_csv(output / 'per_recording' / f'{recording}.csv')
             for recording, group in frame.groupby('recording_id', sort=False)
             if group.region.ne('Region unavailable').any()]
    fig, axes = plt.subplots(int(np.ceil((len(known) + 1) / 3)), 3, figsize=(17, 11), squeeze=False)
    for ax, local in zip(axes.ravel(), known):
        draw_regions(ax, local, palette, cfg.seed)
        row = local.iloc[0]
        ax.set_title(f'{row.session[:10]} · {row.animal}\n{len(local)} recorded units', fontsize=12, pad=12)
    for ax in axes.ravel()[len(known):]:
        ax.set_visible(False)
    legend_axis = axes.ravel()[len(known)]
    legend_axis.set_visible(True)
    legend_axis.axis('off')
    counts = frame.loc[frame.region.ne('Region unavailable')].region.value_counts()
    handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5,
                      label=f'{region} ({counts[region]})') for region, color in palette.items() if region in counts]
    legend_axis.legend(handles=handles, loc='center', ncol=2, frameon=False, fontsize=9,
                       title='Recorded region · total units across panels')
    fig.suptitle('Recordings with anatomy · one point per recorded unit\nIndependent UMAP per recording; same region colors', fontsize=19, y=.97)
    fig.subplots_adjust(left=.04, right=.98, top=.86, bottom=.10, hspace=.42, wspace=.20)
    fig.text(.04, .025, 'CP: blue · ACB: orange. Axes are not aligned across panels.\n'
             f'{cfg.encoder_description}.', fontsize=10)
    fig.savefig(output / 'anatomy_recording_umaps.png', dpi=180, facecolor='white')
    plt.close(fig)


def plot_maps(frame, values, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from umap import UMAP

    output = resolve(cfg.output)
    palette = region_palette(frame)
    counts = frame.region.value_counts()
    regions = [r for r in palette if r in counts]
    handles = [Line2D([], [], marker='o', linestyle='', color=palette[r],
                      label=f'{r} ({counts[r]:,})', markersize=6) for r in regions]
    settings = dict(n_neighbors=min(cfg.neighbors, len(frame) - 1), min_dist=cfg.min_dist,
                    metric='cosine', random_state=cfg.seed, n_jobs=1)
    print(f'Pooled UMAP: {len(frame):,} recorded units from {frame.recording_id.nunique()} recordings', flush=True)
    coordinates = UMAP(**settings).fit_transform(values)
    frame[['umap_1', 'umap_2']] = coordinates
    frame.to_csv(output / 'pooled_coordinates.csv', index=False)
    plot_region_groups(frame, cfg, 'pooled_cp_acb_comparison.png')
    frame.groupby(['recording_id', 'region', 'decoder_label']).size().rename('units').reset_index().to_csv(
        output / 'region_counts.csv', index=False)
    subtitle = (f'One point per recorded unit · mean over active {cfg.window_duration_s:g} s windows throughout pre-optotagging recording\n'
                f'{cfg.encoder_description}; all regions included at inference')
    fig, ax = plt.subplots(figsize=(15, 10))
    draw_regions(ax, frame, palette, cfg.seed)
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5), frameon=False, fontsize=9)
    fig.subplots_adjust(left=.05, right=.76, top=.86, bottom=.10)
    fig.suptitle(f'Recording-pooled neuron embeddings · anatomical region\n'
                 f'{len(frame):,} units · {frame.recording_id.nunique()} recordings', fontsize=19)
    fig.text(.05, .025, subtitle, fontsize=10, linespacing=1.5)
    fig.savefig(output / 'pooled_by_region.png', dpi=180, facecolor='white')
    plt.close(fig)

    sessions = frame.recording_id.drop_duplicates().tolist()
    colors = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('tab20b').colors)
    session_palette = dict(zip(sessions, colors))
    fig, ax = plt.subplots(figsize=(15, 11))
    points = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    ax.scatter(points.umap_1, points.umap_2, c=points.recording_id.map(session_palette), s=8, alpha=.7, linewidths=0)
    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal', xticks=[], yticks=[])
    session_handles = []
    for recording, group in frame.groupby('recording_id', sort=False):
        row = group.iloc[0]
        label = f'{row.session[:10]} · {row.animal} · {row.recording} ({len(group)})'
        session_handles.append(Line2D([], [], marker='o', linestyle='', color=session_palette[recording],
                                     label=label, markersize=5))
    fig.legend(handles=session_handles, loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.06, right=.95, top=.88, bottom=.28)
    fig.suptitle('Same pooled UMAP · recording identity', fontsize=20)
    fig.text(.5, .915, 'Same coordinates as the anatomical-region map; no recording alignment or label-based fitting',
             ha='center', fontsize=11)
    fig.savefig(output / 'pooled_by_recording.png', dpi=180, facecolor='white')
    plt.close(fig)

    # Independent per-recording fits answer the within-recording question.
    session_output = output / 'per_recording'
    session_output.mkdir(exist_ok=True)
    for recording, group in frame.groupby('recording_id', sort=False):
        if len(group) < 4:
            continue
        local = group.copy()
        settings['n_neighbors'] = min(cfg.neighbors, len(group) - 1)
        local[['umap_1', 'umap_2']] = UMAP(**settings).fit_transform(values[group.index])
        local.to_csv(session_output / f'{recording}.csv', index=False)
        fig, ax = plt.subplots(figsize=(9, 7))
        draw_regions(ax, local, palette, cfg.seed)
        local_handles = [Line2D([], [], marker='o', linestyle='', color=palette[r],
                                label=f'{r} ({n})', markersize=6) for r, n in local.region.value_counts().items()]
        ax.legend(handles=local_handles, loc='center left', bbox_to_anchor=(1.01, .5), frameon=False, fontsize=8)
        fig.subplots_adjust(left=.07, right=.71, top=.82, bottom=.14)
        row = local.iloc[0]
        fig.suptitle(f'{row.session[:10]} · animal {row.animal}\n{row.recording} · {len(local)} recorded units', fontsize=15)
        fig.text(.06, .035, 'Independent within-recording UMAP; axes are not aligned across recordings.\n'
                 'One mean embedding per unit; single- and multi-units included.', fontsize=9)
        fig.savefig(session_output / f'{recording}.png', dpi=170, facecolor='white')
        plt.close(fig)
    plot_anatomy_sessions(frame, cfg)
    plot_annotated_pool(frame, values, cfg)
    return frame


def run(cfg):
    require_compute()
    if cfg.batch_size < 1 or cfg.cpu_threads < 1 or cfg.neighbors < 2 or not 0 <= cfg.min_dist <= 1:
        raise ValueError('Invalid batch size, thread count, or UMAP settings')
    torch.set_num_threads(cfg.cpu_threads)
    checkpoint = resolve(cfg.checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    if 'forecast_bins' in saved['config']['model']:
        model = PopulationForecastNuCLR(**saved['config']['model']).to(cfg.device).eval()
        model.load_state_dict(saved['model'], strict=True)
        cfg.encoder_description = 'Contrastive + forecasting encoder trained on CP/ACB only'
    else:
        from src.common.checkpoints import load_model
        from src.data.dataset import BrainsetsDataset
        model, training_cfg, saved = load_model(checkpoint, cfg.device)
        dataset = BrainsetsDataset(OmegaConf.create(training_cfg['data']), training_cfg.get('cohort'))
        if dataset.fingerprint != saved['data_fingerprint']:
            raise ValueError('Training data or selection changed since checkpoint creation')
        if training_cfg['data'].get('regions') is not None or training_cfg['data'].get('tip_sites') is not None:
            raise ValueError('Original NuCLR region export currently requires all regions and probe sites')
        for name, value in [('domain', cfg.domain), ('buffer_s', cfg.buffer_s), ('sorting', list(cfg.sorting))]:
            if training_cfg['data'][name] != value:
                raise ValueError(f'Export {name} must match pretraining')
        saved['recordings'] = {}
        duration = float(training_cfg['sampling']['duration'])
        for key in map(tuple, saved['recording_keys']):
            view = dataset.load_session(*key)
            try:
                if len(window_starts(view.source_intervals, duration)):
                    saved['recordings'][view.recording.path.stem] = dict(
                        source_unit_rows=view.units.source_unit_row.astype(int).tolist())
            finally:
                view.close()
        saved['config']['bin_size_s'] = training_cfg['sampling']['bin_size']
        cfg.encoder_description = 'Original NuCLR · contrastive only · all usable recordings and regions'
    cfg.window_duration_s = model.time_bins * float(saved['config']['bin_size_s'])
    checkpoint_hash = sha256(checkpoint)
    OmegaConf.save(cfg, output / 'config.yaml')
    frame, values, inventory = extract_recordings(cfg, saved, model, checkpoint_hash)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with threadpool_limits(limits=cfg.cpu_threads):
        frame = plot_maps(frame, values, cfg)
    no_anatomy = int(frame.region.eq('Region unavailable').sum())
    page = ['<!doctype html><meta charset="utf-8"><title>Recording-pooled neuron UMAPs</title>',
            '<body style="font:16px/1.6 system-ui;max-width:1250px;margin:35px auto;padding:20px">',
            '<h1>Recording-pooled neuron embeddings</h1>',
            f'<p>{len(frame):,} units across {frame.recording_id.nunique()} recordings. '
            f'{no_anatomy:,} units have no recorded anatomical label and remain labeled “Region unavailable.”</p>',
            '<p>One dot is one recorded unit, not a tracked neuron across sessions. Single- and multi-units are included; '
            'noise labels and units with no spikes in any included window are excluded. Mean embeddings use every '
            f'complete, nonoverlapping {cfg.window_duration_s:g}-second window with spikes in that unit, '
            f'before optotagging with a {cfg.buffer_s:g}-second buffer.</p>',
            f'<p>{html.escape(cfg.encoder_description)}. '
            'This export supplies all retained units in each recording to population attention. '
            'Changing that population context can change an embedding. Anatomy and session labels do not enter UMAP fitting.</p>',
            '<p>Some labels denote broad atlas structures or fiber tracts; they are preserved as recorded. '
            'Visual separation is descriptive, not an anatomical classifier or evidence that a different pretraining cohort is better. '
            'Recordings with missing pre-opto boundaries are not substituted with an unverified interval.</p>',
            '<p>Short recording fragments have much less temporal support; per-unit active-window counts '
            'and per-recording durations are saved in the coordinate and inventory tables.</p>',
            '<p><a href="recording_inventory.csv">Recording coverage and exclusions</a> · '
            '<a href="region_counts.csv">Region counts</a> · <a href="pooled_coordinates.csv">Per-unit coordinates and metadata</a></p>']
    for filename in ['anatomy_cp_acb_comparison.png', 'pooled_cp_acb_comparison.png',
                     'anatomy_pooled_region_recording.png', 'pooled_by_region.png',
                     'pooled_by_recording.png', 'anatomy_recording_umaps.png']:
        page.append(f'<h2>{filename.replace("_", " ").removesuffix(".png")}</h2><img style="max-width:100%" src="{filename}">')
    page.append('<h2>Individual recording maps</h2><ul>')
    for recording in frame.recording_id.drop_duplicates():
        filename = f'per_recording/{recording}.png'
        if (output / filename).exists():
            page.append(f'<li><a href="{filename}">{html.escape(recording)}</a></li>')
    page.append('</ul></body>')
    (output / 'index.html').write_text('\n'.join(page))
    print(inventory.groupby('status').size().to_string(), flush=True)
    print(frame.region.value_counts().to_string(), flush=True)
    print(f'Saved {len(frame):,} unit embeddings and plots to {output}', flush=True)
