"""Compare bout-response curves across time without correlation-based trial filtering."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from threadpoolctl import threadpool_limits
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def shape_distance(first, second):
    """1 minus Pearson correlation across response bins; flat curves are undefined."""
    first = first - first.mean(axis=-1, keepdims=True)
    second = second - second.mean(axis=-1, keepdims=True)
    denominator = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    correlation = np.divide((first * second).sum(axis=-1), denominator,
                            out=np.full(denominator.shape, np.nan), where=denominator > 1e-12)
    return 1 - np.clip(correlation, -1, 1)


def compare_groups(curves, reference, local):
    """Cross-fit on fixed alternating trial splits to prevent self-comparisons."""
    reference_halves = [reference[reference % 2 == split] for split in range(2)]
    local_halves = [local[local % 2 == split] for split in range(2)]
    if any(not len(group) for group in reference_halves + local_halves):
        raise ValueError('Each estimate needs trials in both independent splits')
    reference_means = [curves[group].mean(axis=0) for group in reference_halves]
    local_means = [curves[group].mean(axis=0) for group in local_halves]
    # Trial identities belong to one split for the whole condition, including overlaps.
    for split in range(2):
        assert not np.intersect1d(reference_halves[split], local_halves[1 - split]).size
    distance = (shape_distance(reference_means[0], local_means[1])
                + shape_distance(reference_means[1], local_means[0])) / 2
    local_variability = shape_distance(local_means[0], local_means[1])
    return distance, local_variability


def temporal_groups(times, centers, count, maximum_window):
    """Earliest compact reference and nearest consecutive trials on a common time grid."""
    if count < 4 or count % 2 or np.any(np.diff(times) < 0):
        raise ValueError('Use sorted trial times and an even trial count of at least four')
    candidates = [i for i in range(len(times) - count + 1)
                  if times[i + count - 1] - times[i] <= maximum_window]
    if not candidates:
        raise ValueError('No early reference with sufficient trials inside the maximum window')
    reference = np.arange(candidates[0], candidates[0] + count)
    groups = []
    for center in centers:
        available = np.flatnonzero(abs(times - center) <= maximum_window / 2)
        if len(available) < count:
            groups.append(None)
            continue
        nearest = available[np.argsort(abs(times[available] - center), kind='stable')[:count]]
        nearest.sort()
        assert np.all(np.diff(nearest) == 1)
        groups.append(nearest)
    return reference, groups


def plot(cfg, units, order, values, centers, end_s, references, mode):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), sharex=True, sharey=True)
    names = ['CP', 'ACB', 'D1', 'D2', 'Unlabeled']
    colors = ['#c99419', '#334b62', '#7b3294', '#008837', '#bdbdbd']
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad('#eeeeee')
    for condition_index, (condition, ax) in enumerate(zip(CONDITIONS, axes.ravel())):
        image = ax.imshow(values[condition_index, order], aspect='auto', interpolation='nearest',
                          cmap=cmap, vmin=0, vmax=2,
                          extent=[0, end_s / 60, len(order), 0])
        for position, column, labels, palette in [(-.075, 'ccf_acronym', names[:2], colors[:2]),
                                                  (-.04, 'label', names[2:], colors[2:])]:
            codes = units.iloc[order][column].map({name: i for i, name in enumerate(labels)})
            if codes.isna().any():
                raise ValueError(f'Unexpected {column} annotation')
            strip = ax.inset_axes([position, 0, .022, 1])
            strip.imshow(codes.to_numpy()[:, None], aspect='auto', interpolation='nearest',
                         cmap=ListedColormap(palette), vmin=-.5, vmax=len(labels) - .5,
                         extent=[0, 1, len(order), 0])
            strip.set_axis_off()
        start, stop = references[condition_index]
        reference_strip = ax.inset_axes([0, 1.015, 1, .025])
        reference_strip.set(xlim=(0, end_s / 60), ylim=(0, 1))
        reference_strip.axvspan(start / 60, stop / 60, color='#459e97')
        reference_strip.set_axis_off()
        ax.set(xticks=np.arange(0, end_s / 60 + 1, 15), yticks=[],
               xlabel='Recording time (min)', ylabel='Units · same order in all panels',
               title=f'{condition.replace("_", " · ").upper()}\n'
                     f'Early reference: {start / 60:.1f}–{stop / 60:.1f} min')
        ax.title.set_y(1.055)
        ax.yaxis.labelpad = 38
    title = ('Bout-response shape difference from the early reference' if mode == 'reference'
             else 'Local response-shape variability between independent trial groups')
    fig.suptitle(f'December 10 · {title}', fontsize=17, y=.985)
    fig.legend(handles=[Patch(facecolor=color, label=name) for name, color in zip(names, colors)],
               loc='upper center', bbox_to_anchor=(.5, .952), ncol=5, frameon=False,
               title=f'{len(order)} CP/ACB units · region (outer strip) · cell label (inner strip)')
    fig.subplots_adjust(left=.12, right=.86, top=.81, bottom=.16, hspace=.52, wspace=.33)
    color_axis = fig.add_axes([.9, .28, .017, .42])
    label = ('Shape difference from early reference · 1 − r' if mode == 'reference'
             else 'Difference between local trial splits · 1 − r')
    fig.colorbar(image, cax=color_axis, label=label, ticks=[0, .5, 1, 1.5, 2])
    half = int(cfg.trials_per_estimate) // 2
    fig.text(.09, .055,
             f'{float(cfg.bin_size_s) * 1000:g}-ms bins · No smoothing · Bout onset −{cfg.before_s:g} to +{cfg.after_s:g} s · Equal trial weights.\n'
             f'{cfg.trials_per_estimate} nearest same-condition trials within ±{float(cfg.maximum_window_s) / 120:g} min; estimates every {float(cfg.step_s) / 60:g} min. '
             f'Two disjoint {half}-trial splits prevent self-comparison.\n'
             'Dark = similar shape; bright = different shape. Pale gray = insufficient trials or a flat split-mean response.\n'
             'Observed differences include sampling variability; see the companion local-split figure. Teal bars mark the early reference periods.', fontsize=9)
    suffix = 'vs_early_reference' if mode == 'reference' else 'local_split_variability'
    path = resolve(cfg.output) / f'bout_response_shape_{suffix}.png'
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    units = pd.read_csv(source / 'units.csv')
    # These events precede all neuron-specific correlation/cluster selection.
    events = pd.read_csv(source / 'psth_bout_events.csv')
    if events.empty or events.event_index.duplicated().any():
        raise ValueError('Expected nonempty, unique bout events')
    if not set(events.condition).issubset(CONDITIONS):
        raise ValueError('Unexpected choice/outcome condition')
    trials = events.groupby(['condition', 'trial_index']).onset_s.min().reset_index().sort_values('onset_s').reset_index(drop=True)
    if trials.trial_index.duplicated().any():
        raise ValueError('Each trial must belong to exactly one condition')
    trial_lookup = pd.Series(trials.index, index=trials.trial_index)
    event_trial_indices = trial_lookup.loc[events.trial_index].to_numpy()
    dt = float(cfg.bin_size_s)
    before, after = float(cfg.before_s), float(cfg.after_s)
    if min(dt, before, after, float(cfg.step_s), float(cfg.maximum_window_s)) <= 0:
        raise ValueError('Time settings must be positive')
    bins = int(round((before + after) / dt))
    if not np.isclose(bins * dt, before + after):
        raise ValueError('Peri-event duration must be an integer number of bins')
    edges = np.linspace(-before, after, bins + 1)
    curves = np.empty((len(trials), len(units), bins), np.float32)
    bouts_per_trial = np.bincount(event_trial_indices)
    print(f'Computing {len(trials)} trial curves for {len(units)} units, without correlation-based selection', flush=True)
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        peri_start = events.onset_s.to_numpy() - before
        peri_stop = events.onset_s.to_numpy() + after
        valid = np.zeros(len(events), dtype=bool)
        for start, stop in bounds:
            valid |= (peri_start >= start) & (peri_stop <= stop)
        if not valid.all():
            raise ValueError('Saved bout windows extend outside the behavior domain')
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id.astype(int), units.id.astype(int))
        event_edges = events.onset_s.to_numpy()[:, None] + edges
        for unit_index, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row)) - origin
            if np.any(np.diff(spikes) < 0):
                raise ValueError('Unsorted spike times')
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=1)
            trial_counts = np.zeros((len(trials), bins), dtype=float)
            np.add.at(trial_counts, event_trial_indices, counts)
            curves[:, unit_index] = trial_counts / bouts_per_trial[:, None] / dt
    count, step = int(cfg.trials_per_estimate), float(cfg.step_s)
    end_s = np.ceil(events.onset_s.max() / step) * step
    centers = np.arange(step / 2, end_s, step)
    distances = np.full((4, len(units), len(centers)), np.nan)
    variability = np.full_like(distances, np.nan)
    references = []
    reference_shapes = []
    reference_quality = []
    selections = []
    support = []
    for condition_index, condition in enumerate(CONDITIONS):
        positions = np.flatnonzero(trials.condition.eq(condition))
        times = trials.onset_s.to_numpy()[positions]
        response = curves[positions].astype(float)
        reference, groups = temporal_groups(times, centers, count, float(cfg.maximum_window_s))
        references.append((times[reference[0]], times[reference[-1]]))
        reference_shapes.append(response[reference].mean(axis=0))
        reference_distance, _ = compare_groups(response, reference, reference)
        for unit_index in range(len(units)):
            reference_quality.append(dict(condition=condition, unit_id=int(units.id.iloc[unit_index]),
                                          reference_split_r=1 - reference_distance[unit_index]))
        for role, window, group in [('reference', -1, reference)] + [('local', w, g) for w, g in enumerate(groups) if g is not None]:
            for i in group:
                selections.append(dict(condition=condition, role=role, window=window,
                                       trial_index=int(trials.trial_index.iloc[positions[i]]), split=int(i % 2)))
        for window, (center, group) in enumerate(zip(centers, groups)):
            available = int((abs(times - center) <= float(cfg.maximum_window_s) / 2).sum())
            support.append(dict(condition=condition, window=window, center_min=center / 60,
                                available_trials=available, used_trials=0 if group is None else len(group),
                                start_min=np.nan if group is None else times[group[0]] / 60,
                                stop_min=np.nan if group is None else times[group[-1]] / 60))
            if group is not None:
                distances[condition_index, :, window], variability[condition_index, :, window] = compare_groups(response, reference, group)
        print(f'{condition}: {len(times)} trials; reference {references[-1][0] / 60:.1f}–{references[-1][1] / 60:.1f} min; '
              f'{sum(g is not None for g in groups)}/{len(groups)} supported columns', flush=True)
    reference_shapes = np.stack(reference_shapes)
    centered = reference_shapes - reference_shapes.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    normalized = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 1e-12)
    features = normalized.transpose(1, 0, 2).reshape(len(units), -1)
    feature_norms = np.linalg.norm(features, axis=-1, keepdims=True)
    features = np.divide(features, feature_norms, out=np.zeros_like(features), where=feature_norms > 1e-12)
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        pairwise = np.clip(1 - features @ features.T, 0, 2)
        pairwise = (pairwise + pairwise.T) / 2
        np.fill_diagonal(pairwise, 0)
        order = leaves_list(linkage(squareform(pairwise, checks=False), method='average', optimal_ordering=True))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/shape_drift.npz', distance=distances, local_split_distance=variability,
                        centers_s=centers, row_order=order, reference_intervals_s=references,
                        reference_shapes_hz=reference_shapes, bin_edges_s=edges)
    np.savez_compressed(output / 'cache/per_trial_responses.npz', mean_rate_hz=curves,
                        trial_ids=trials.trial_index.to_numpy(), conditions=trials.condition.to_numpy(dtype=str),
                        times_s=trials.onset_s.to_numpy(), bin_edges_s=edges)
    row_table = units.iloc[order][['id', 'ccf_acronym', 'label', 'decoder_label', 'source_unit_row']].copy()
    row_table.insert(0, 'row_rank', np.arange(1, len(order) + 1))
    row_table.to_csv(output / 'row_order.csv', index=False)
    pd.DataFrame(reference_quality).to_csv(output / 'reference_quality.csv', index=False)
    pd.DataFrame(selections).to_csv(output / 'trial_groups.csv', index=False)
    pd.DataFrame(support).to_csv(output / 'window_support.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    for values, mode in [(distances, 'reference'), (variability, 'local')]:
        print(plot(cfg, units, order, values, centers, end_s, references, mode))
