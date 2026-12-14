"""Reorder cached cue timing estimates using neuron and population embeddings."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist, squareform

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import selected_units
from src.experiments.forecasting.cue_trial import cue_counts
from src.models.population_forecast import PopulationForecastNuCLR


@torch.inference_mode()
def extract_features(cfg, units, trials):
    source = Path(cfg.latent_source)
    metadata = OmegaConf.load(source / 'config.yaml')
    checkpoint_path = Path(metadata.checkpoint)
    checkpoint_hash = sha256(checkpoint_path)
    if checkpoint_hash != metadata.checkpoint_sha256:
        raise ValueError('Checkpoint differs from the geometry-trained trial export')
    provenance = dict(checkpoint_sha256=checkpoint_hash, source_identity=metadata.source_identity,
                      units_sha256=sha256(Path(cfg.timing_source) / 'units.csv'),
                      trials_sha256=sha256(Path(cfg.timing_source) / 'trials.csv'),
                      neuron_feature='Mean of L2-normalized 128D embeddings over all trials and both cue phases',
                      trial_feature='Concatenated raw 32D states from [-1,0) and [0,1) s relative to cue')
    cache = Path(cfg.output) / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / 'features.npz').exists():
        if OmegaConf.to_container(OmegaConf.load(cache / 'extraction.yaml')) != provenance:
            raise ValueError('Embedding cache provenance changed')
        with np.load(cache / 'features.npz') as data:
            return data['neuron'], data['trial'], provenance
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    training = OmegaConf.create(checkpoint['config'])
    if training.model.time_bins * training.bin_size_s != 1:
        raise ValueError('Expected one-second model contexts')
    with Recording(metadata.recording) as recording:
        _, model_units = selected_units(recording, training.regions, training.sorting)
        expected = checkpoint['recordings'][metadata.recording]
        if (recording.identity != metadata.source_identity
                or recording.identity != expected['source_identity']
                or model_units.source_unit_row.to_list() != expected['source_unit_rows']):
            raise ValueError('Recording or model neuron identities changed')
        if (units.source_unit_row.duplicated().any()
                or set(units.source_unit_row) != set(model_units.source_unit_row)):
            raise ValueError('Timing and model neuron sets differ')
        unit_order = pd.Index(model_units.source_unit_row).get_indexer(units.source_unit_row)
        np.testing.assert_array_equal(model_units.global_unit_id.to_numpy()[unit_order], units.global_unit_id)
        counts = cue_counts(recording, model_units, trials.goCue_start_time.to_numpy(),
                            training.model.time_bins, training.bin_size_s)
    torch.set_num_threads(cfg.cpu_threads)
    model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    neuron_sum = np.zeros((len(units), training.model.dim), dtype=np.float64)
    states = []
    half = training.model.time_bins
    for start in range(0, len(trials), cfg.batch_size):
        batch = torch.as_tensor(counts[start:start + cfg.batch_size], dtype=torch.float32, device=cfg.device)
        phases = []
        for phase in [batch[..., :half], batch[..., half:]]:
            result = model(phase)
            embedding = result.embedding.cpu().numpy()
            norms = np.linalg.norm(embedding, axis=-1, keepdims=True)
            if not np.isfinite(embedding).all() or np.any(norms == 0):
                raise ValueError('Invalid neuron embeddings')
            neuron_sum += (embedding / norms).sum(0, dtype=np.float64)[unit_order]
            phases.append(result.population_state.cpu().numpy())
        states.append(np.concatenate(phases, axis=1))
    neuron = neuron_sum / (2 * len(trials))
    trial = np.concatenate(states)
    # Check exact trial/clock alignment against the other chat's existing export.
    reference_table = pd.read_csv(source / 'coordinates.csv')
    matched = pd.Index(trials.stored_trial_index).get_indexer(reference_table.stored_trial_index)
    # Timing maps require the complete [-2,+3] s interval; the latent export uses
    # [-1,+1] s and excludes no-response trials. Validate their shared trials.
    shared = matched >= 0
    if not shared.any() or trials.stored_trial_index.duplicated().any():
        raise ValueError('No unique shared trials for validating model extraction')
    np.testing.assert_allclose(trials.goCue_start_time.to_numpy()[matched[shared]], reference_table.goCue_start_time[shared])
    with np.load(source / 'trial_features.npz') as reference:
        np.testing.assert_allclose(trial[matched[shared]], reference['dynamic'][shared], atol=2e-5, rtol=2e-5)
    np.savez_compressed(cache / 'features.npz', neuron=neuron, trial=trial)
    OmegaConf.save(OmegaConf.create(provenance), cache / 'extraction.yaml')
    print(f'Extracted {len(trials)} trials and {len(units)} neurons; matched {shared.sum()} existing trial states', flush=True)
    return neuron, trial, provenance


def embedding_order(features, metric):
    distances = pdist(features, metric=metric)
    if not np.isfinite(distances).all():
        raise ValueError('Nonfinite embedding distances')
    distances = np.maximum(distances, 0)
    order = leaves_list(linkage(distances, method='average', optimal_ordering=True))
    return order, squareform(distances)


def plot_map(output, name, units, arrays, support, row_order, column_order):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    subset = units.iloc[row_order].copy().reset_index(drop=True)
    direction = arrays['dominant'][row_order]
    profiles = arrays['local_profiles'][:, row_order].transpose(1, 0, 2)
    nonflat = np.isfinite(profiles).all(2) & (np.ptp(profiles, axis=2) > 1e-7)
    timing = arrays['latency'][direction, row_order].copy()
    timing[~nonflat] = np.nan
    median = np.array([np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else np.nan for row in timing])
    change = timing - median[:, None]
    amplitude = arrays['amplitude'][direction, row_order] * np.where(direction == 0, 1, -1)[:, None]
    subset['unit_index'] = row_order
    subset['display_row'] = np.arange(len(row_order))
    subset['response_tracked'] = np.where(direction == 0, 'peak', 'trough')
    subset['shown_windows'] = nonflat.sum(1)
    subset.to_csv(output / f'{name}_rows.csv', index=False)
    sequential = plt.get_cmap('viridis').copy()
    diverging = plt.get_cmap('RdBu_r').copy()
    sequential.set_bad('#dddddd')
    diverging.set_bad('#dddddd')
    amplitude_max = max(1., float(np.nanmax(abs(amplitude))))
    figure = plt.figure(figsize=(17, 15))
    grid = figure.add_gridspec(2, 3, height_ratios=[.28, 12], left=.085, right=.98,
                              bottom=.13, top=.89, hspace=.04, wspace=.17)
    axes = [figure.add_subplot(grid[1, i]) for i in range(3)]
    centers = support.center_min.to_numpy()[column_order]
    values = [timing, change, amplitude]
    titles = ['Time of selected peak / trough', 'Timing change from unit median', 'Firing change at that time']
    labels = ['Seconds after cue', 'Seconds relative to unit median', 'Change from precue rate (Hz; symmetric-log colors)']
    for i, (ax, value, title, label) in enumerate(zip(axes, values, titles, labels)):
        strip = figure.add_subplot(grid[0, i])
        strip.imshow(centers[None], aspect='auto', cmap='plasma', vmin=0, vmax=75)
        strip.set(xticks=[], yticks=[], title=title)
        if i == 0:
            strip.set_ylabel('Time', rotation=0, labelpad=22, fontsize=9)
        kwargs = dict(cmap=sequential, vmin=0, vmax=2) if i == 0 else dict(cmap=diverging, vmin=-1, vmax=1)
        if i == 2:
            kwargs = dict(cmap=diverging, norm=SymLogNorm(linthresh=.5, vmin=-amplitude_max, vmax=amplitude_max))
        im = ax.imshow(value[:, column_order], interpolation='nearest', aspect='auto', **kwargs)
        ax.set_xticks(np.arange(len(centers)), [f'{v:g}' for v in centers], fontsize=9)
        ax.set_xlabel('Window center (recording min) · ordered by dynamic-state similarity', fontsize=9)
        if i == 0:
            stride = 1 if len(subset) < 200 else 8
            ticks = np.unique(np.r_[np.arange(0, len(subset), stride), np.flatnonzero(subset.id.eq(344))])
            ax.set_yticks(ticks, [f'{subset.ccf_acronym.iloc[j]} {subset.id.iloc[j]} '
                                 f'{"↑" if direction[j] == 0 else "↓"}' for j in ticks],
                         fontsize=5 if stride == 1 else 7)
            ax.set_ylabel('Neurons ordered by static-embedding similarity · ↑ peak / ↓ trough')
        else:
            ax.set_yticks([])
        colorbar = figure.colorbar(im, ax=ax, orientation='horizontal', fraction=.025, pad=.055, label=label,
                                  extend='both' if i == 1 else 'neither')
        if i == 2:
            ticks = [v for v in [-100, -10, -1, 0, 1, 10, 100] if abs(v) <= amplitude_max]
            colorbar.set_ticks(ticks, labels=[str(v) for v in ticks])
    figure.suptitle(f'December 10 · {len(subset)} neurons · Cue-response timing ordered by model embeddings\n'
                   'Geometry-trained forecast model · rows: neuron similarity · columns: population-state similarity',
                   fontsize=16, y=.97)
    figure.text(.085, .925, 'Time strip: dark purple = early recording, yellow = late recording. '
                'Column labels give original times; columns are no longer chronological.', fontsize=10)
    figure.text(.085, .035, 'Rows: mean normalized neuron embeddings across 526 cue-centered trials (cosine distance). '
                'Columns: mean pre/post trial states within each 10-min window (Euclidean distance).\n'
                'Both axes use average-linkage clustering with optimal leaf ordering; response timing is not used to determine either order.\n'
                'All estimates retained without strength/uncertainty filtering. Gray timing cells have flat/missing profiles. '
                'Windows overlap by 5 min; ordering alone does not establish biological clusters.', fontsize=9)
    figure.savefig(output / f'{name}.png', dpi=180)
    plt.close(figure)
    print(f'{name}: {len(subset)} neurons, {nonflat.sum()} nonflat timing estimates retained', flush=True)


def plot_order_comparisons(output, units, arrays, support, regular_rows, embedding_rows, embedding_columns):
    """Cross the two row orders with the two column orders, keeping values fixed."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    count = len(units)
    indices = np.arange(count)
    direction = arrays['dominant']
    profiles = arrays['local_profiles'].transpose(1, 0, 2)
    nonflat = np.isfinite(profiles).all(2) & (np.ptp(profiles, axis=2) > 1e-7)
    timing = arrays['latency'][direction, indices].copy()
    timing[~nonflat] = np.nan
    medians = np.array([np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else np.nan for row in timing])
    amplitude = arrays['amplitude'][direction, indices] * np.where(direction == 0, 1, -1)[:, None]
    limit = max(1., float(np.nanmax(abs(amplitude))))
    chronological = np.argsort(support.center_min.to_numpy())
    sequential = plt.get_cmap('viridis').copy()
    diverging = plt.get_cmap('RdBu_r').copy()
    sequential.set_bad('#dddddd')
    diverging.set_bad('#dddddd')
    views = [
        ('timing', timing, 'Time of cue-response peak / trough', 'Seconds after cue',
         dict(cmap=sequential, vmin=0, vmax=2)),
        ('timing_change', timing - medians[:, None], 'Timing change from each neuron’s median',
         'Seconds relative to unit median', dict(cmap=diverging, vmin=-1, vmax=1)),
        ('response_strength', amplitude, 'Firing change at the selected peak / trough',
         'Change from precue rate (Hz; symmetric-log colors)',
         dict(cmap=diverging, norm=SymLogNorm(linthresh=.5, vmin=-limit, vmax=limit))),
    ]
    for name, values, title, color_label, colors in views:
        figure, axes = plt.subplots(2, 2, figsize=(17, 17))
        for row, row_order in enumerate([regular_rows, embedding_rows]):
            for column, column_order in enumerate([chronological, embedding_columns]):
                ax = axes[row, column]
                displayed = values[np.ix_(row_order, column_order)]
                # A comparison must be a pure permutation, including missing values.
                np.testing.assert_equal(displayed[np.ix_(np.argsort(row_order), np.argsort(column_order))], values)
                im = ax.imshow(displayed, aspect='auto', interpolation='nearest', **colors)
                centers = support.center_min.to_numpy()[column_order]
                ax.set_xticks(np.arange(len(centers)), [f'{v:g}' for v in centers], fontsize=9)
                ax.set_xlabel('Original window center (recording min)', fontsize=10)
                ticks = np.arange(0, count, 16)
                shown = units.iloc[row_order]
                ax.set_yticks(ticks, [f'{shown.ccf_acronym.iloc[j]} {shown.id.iloc[j]}' for j in ticks], fontsize=7)
                row_label = 'Regular neuron order (region / depth)' if row == 0 else 'Static-embedding neuron order'
                col_label = 'Chronological windows' if column == 0 else 'Dynamic-embedding window order'
                ax.set_ylabel(row_label, fontsize=11)
                ax.set_title(f'{"ABCD"[2 * row + column]} · {col_label}', fontsize=13, pad=24)
                strip = ax.inset_axes([0, 1.012, 1, .018])
                strip.imshow(centers[None], aspect='auto', cmap='plasma', vmin=0, vmax=75)
                strip.set(xticks=[], yticks=[])
        figure.suptitle(f'December 10 · All {count} neurons · {title}\n'
                       'Top: regular rows · Bottom: static-embedding rows | Left: chronological columns · Right: dynamic-embedding columns',
                       fontsize=14, y=.975)
        figure.text(.085, .925, 'Same values and color scale in all four panels. Time strip: dark purple = early, yellow = late.', fontsize=10)
        figure.subplots_adjust(left=.085, right=.98, top=.88, bottom=.135, hspace=.25, wspace=.2)
        color_axis = figure.add_axes([.27, .075, .5, .014])
        bar = figure.colorbar(im, cax=color_axis, orientation='horizontal', label=color_label,
                             extend='both' if name == 'timing_change' else 'neither')
        if name == 'response_strength':
            ticks = [v for v in [-100, -10, -1, 0, 1, 10, 100] if abs(v) <= limit]
            bar.set_ticks(ticks, labels=[str(v) for v in ticks])
        figure.text(.085, .023, 'Regular rows reproduce the original region/depth order. Embedding orders come from the retrained functional-geometry forecast model.\n'
                    'All neurons and estimates retained; gray timing cells have flat/missing profiles. Each column pools 10 min of trials (5-min overlap).\n'
                    'Averages of cue-centered embeddings determine the embedding orders; response timings are not used for sorting.', fontsize=9)
        figure.savefig(output / f'ordering_comparison_{name}.png', dpi=180)
        plt.close(figure)
    print('Saved three 2×2 ordering comparisons; all panels verified as pure permutations', flush=True)


def run(cfg):
    source, output = Path(cfg.timing_source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    units, trials = pd.read_csv(source / 'units.csv'), pd.read_csv(source / 'trials.csv')
    support = pd.read_csv(source / 'window_support.csv')
    with np.load(source / 'cache/responses.npz') as stored:
        arrays = {key: stored[key] for key in ['dominant', 'latency', 'amplitude', 'local_profiles']}
    neuron, trial, provenance = extract_features(cfg, units, trials)
    windows = []
    for window in support.itertuples():
        selected = trials.goCue_start_time.ge(60 * window.start_min) & trials.goCue_start_time.lt(60 * window.stop_min)
        if selected.sum() != window.trials:
            raise ValueError('Embedding and timing window trial membership differs')
        windows.append(trial[selected].mean(0))
    windows = np.asarray(windows)
    rows, row_distances = embedding_order(neuron, cfg.row_metric)
    columns, column_distances = embedding_order(windows, cfg.column_metric)
    # Orient the otherwise arbitrary whole-axis reversal early-to-late at its ends.
    if support.center_min.iloc[columns[0]] > support.center_min.iloc[columns[-1]]:
        columns = columns[::-1]
    reordered = support.iloc[columns].copy()
    reordered.insert(0, 'display_column', np.arange(len(columns)))
    reordered.to_csv(output / 'columns.csv', index=False)
    np.savez_compressed(output / 'cache/ordering.npz', row_order=rows, column_order=columns,
                        neuron_distances=row_distances, window_distances=column_distances,
                        window_states=windows)
    OmegaConf.save(OmegaConf.merge(cfg, provenance, dict(
        ordering='Average linkage with optimal leaf ordering; no response-timing features',
        column_feature='Mean concatenated pre/post trial states using exact original timing-window trial membership')),
        output / 'config.yaml')
    plot_map(output, 'population_embedding_order', units, arrays, support, rows, columns)
    metrics = pd.read_csv(source / 'timing_groups.csv')
    remaining = metrics.loc[metrics.dominant & metrics.group.eq('Limited timing support'), 'unit_index']
    plot_map(output, 'remaining175_embedding_order', units, arrays, support,
             rows[np.isin(rows, remaining)], columns)
    regular = pd.read_csv(source / 'population_all_estimates_rows.csv')
    regular_rows = pd.Index(units.global_unit_id).get_indexer(regular.global_unit_id)
    if sorted(regular_rows.tolist()) != list(range(len(units))):
        raise ValueError('Original regular row ordering does not contain each neuron exactly once')
    plot_order_comparisons(output, units, arrays, support, regular_rows, rows, columns)
    print('Column centers (min):', support.center_min.to_numpy()[columns].tolist(), flush=True)

