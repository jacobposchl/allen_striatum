"""Unsmoothed, equal-trial-weight bout PSTHs with a continuous shape ordering."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize, SymLogNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def bout_baseline_rates(cfg, units, ids, edges, cached_rates):
    """Compute bout-matched trial baselines, then average trials with equal weight."""
    source = resolve(cfg.source)
    events = pd.read_csv(source / 'psth_bout_events.csv').set_index('event_index')
    selected = pd.read_csv(source / 'psth_selected_unit_bouts.csv')
    baseline = np.full(cached_rates.shape[:2], np.nan)
    start, stop = float(cfg.baseline_start_s), float(cfg.baseline_stop_s)
    if not start < stop <= 0:
        raise ValueError('Baseline must be a positive-duration pre-onset interval')
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        for unit_index, part in selected.loc[selected.unit_index.isin(ids)].groupby('unit_index'):
            np.testing.assert_array_equal(part.unit_id, np.full(len(part), units.iloc[unit_index].id))
            spikes = recording.spikes(int(units.iloc[unit_index].source_unit_row)) - origin
            for condition, rows in part.groupby('condition'):
                matched = events.loc[rows.event_index]
                np.testing.assert_array_equal(matched.trial_index, rows.trial_index)
                np.testing.assert_array_equal(matched.condition, rows.condition)
                onsets = matched.onset_s.to_numpy()
                if np.any(onsets + start < 0):
                    raise ValueError('A baseline extends before recording start')
                baseline_counts = np.diff(np.searchsorted(
                    spikes, onsets[:, None] + [start, stop], side='left'), axis=1).ravel()
                _, inverse = np.unique(rows.trial_index, return_inverse=True)
                weights = np.bincount(inverse)
                condition_index = CONDITIONS.index(condition)
                trial_baselines = np.bincount(inverse, weights=baseline_counts) / weights / (stop - start)
                baseline[condition_index, unit_index] = trial_baselines.mean()
                # Recompute responses to verify the cached rate and neuron mapping.
                counts = np.diff(np.searchsorted(spikes, onsets[:, None] + edges, side='left'), axis=1)
                trial_counts = np.zeros((len(weights), len(edges) - 1))
                np.add.at(trial_counts, inverse, counts)
                trial_rates = trial_counts / weights[:, None] / np.diff(edges)
                rate = trial_rates.mean(axis=0)
                np.testing.assert_allclose(rate, cached_rates[condition_index, unit_index], atol=1e-9)
    return baseline


def bout_rate_order(cfg, units, ids):
    """Rank by onset-to-offset rate minus baseline, averaging bouts then trials."""
    source = resolve(cfg.source)
    events = pd.read_csv(source / 'psth_bout_events.csv').set_index('event_index')
    selected = pd.read_csv(source / 'psth_selected_unit_bouts.csv')
    start, stop = float(cfg.baseline_start_s), float(cfg.baseline_stop_s)
    gap = float(cfg.bout_gap_s)
    if not np.isfinite([start, stop, gap]).all() or not start < stop <= 0 or gap <= 0:
        raise ValueError('Require a finite pre-onset baseline and a positive bout gap')
    records = []
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        contacts = np.sort(np.concatenate([
            recording.events(side + '_lick') - origin for side in ['left', 'right']]))
        if not len(contacts):
            raise ValueError('No lick contacts available to recover bout offsets')
        starts = np.r_[0, np.flatnonzero(np.diff(contacts) > gap) + 1]
        ends = np.r_[starts[1:] - 1, len(contacts) - 1]
        onsets, offsets = contacts[starts], contacts[ends]
        # CSV round trips can place a saved onset just to either side of its timestamp.
        right = np.clip(np.searchsorted(onsets, events.onset_s), 0, len(onsets) - 1)
        left = np.maximum(right - 1, 0)
        nearest = np.where(np.abs(onsets[left] - events.onset_s.to_numpy()) <
                           np.abs(onsets[right] - events.onset_s.to_numpy()), left, right)
        np.testing.assert_allclose(onsets[nearest], events.onset_s, rtol=0, atol=1e-8)
        events['onset_s'] = onsets[nearest]
        events['offset_s'] = offsets[nearest]
        events['duration_s'] = offsets[nearest] - onsets[nearest]
        for unit_index in ids:
            rows = selected.loc[selected.unit_index.eq(unit_index)]
            matched = events.loc[rows.event_index].copy()
            np.testing.assert_array_equal(rows.unit_id, np.full(len(rows), units.iloc[unit_index].id))
            np.testing.assert_array_equal(matched.trial_index, rows.trial_index)
            np.testing.assert_array_equal(matched.condition, rows.condition)
            valid = matched.loc[matched.duration_s > 0].copy()
            if valid.empty:
                raise ValueError(f'No positive-duration bouts for unit {units.iloc[unit_index].id}')
            onset, offset = valid.onset_s.to_numpy(), valid.offset_s.to_numpy()
            if np.any(onset + start < 0):
                raise ValueError('A baseline extends before recording start')
            spikes = recording.spikes(int(units.iloc[unit_index].source_unit_row)) - origin
            counts = np.searchsorted(spikes, offset, side='left') - np.searchsorted(spikes, onset, side='left')
            baseline_counts = np.diff(np.searchsorted(
                spikes, onset[:, None] + [start, stop], side='left'), axis=1).ravel()
            valid['rate_change_hz'] = counts / (offset - onset) - baseline_counts / (stop - start)
            trial_changes = valid.groupby('trial_index').rate_change_hz.mean()
            records.append(dict(unit_index=unit_index, unit_id=units.iloc[unit_index].id,
                                mean_bout_rate_minus_baseline_hz=trial_changes.mean(),
                                ordering_trials=len(trial_changes), ordering_bouts=len(valid),
                                excluded_zero_duration_bouts=len(matched) - len(valid)))
    order = pd.DataFrame(records).sort_values(
        ['mean_bout_rate_minus_baseline_hz', 'unit_id'], ascending=[False, True])
    if not np.isfinite(order.mean_bout_rate_minus_baseline_hz).all():
        raise ValueError('Nonfinite within-bout rate changes')
    return order


def plot_finite_drift(cfg):
    """Plot QC-filtered PSTHs; baseline-relative rows rank by within-bout change."""
    source, output = resolve(cfg.source), resolve(cfg.output)
    units = pd.read_csv(source / 'units.csv')
    with Recording(cfg.recording) as recording:
        metadata = recording.units.set_index('id').loc[units.id]
    np.testing.assert_allclose(units.drift_ptp, metadata.drift_ptp, equal_nan=True)
    finite_drift = np.isfinite(metadata.drift_ptp.to_numpy(float))
    passing_qc = metadata.default_qc.eq(True).fillna(False).to_numpy(dtype=bool)
    keep = finite_drift & passing_qc
    if not keep.any():
        raise ValueError('No neurons with finite drift_ptp and default_qc == True remain')
    order = pd.read_csv(output / 'psth_row_order.csv')
    with np.load(output / 'cache/bout_onset_trial_psth.npz') as cached:
        values = cached['row_zscore']
        raw_rates = cached['mean_rate_hz']
        edges = cached['bin_edges_s']
    if values.shape[1] != len(units):
        raise ValueError('Cached responses do not match the source neuron table')
    times = (edges[:-1] + edges[1:]) / 2
    ids = np.flatnonzero(keep)
    baseline_relative = bool(cfg.get('baseline_relative', False))
    if baseline_relative:
        shared = bout_rate_order(cfg, units, ids)
    else:
        curves = np.nanmean(values[:, ids], axis=0)
        onset = np.array([np.interp(0, times, curve) for curve in curves])
        post = np.flatnonzero(times > 0)
        peak_bins = post[np.argmax(np.abs(curves[:, post]), axis=1)]
        peaks = curves[np.arange(len(ids)), peak_bins]
        slopes = (peaks - onset) / times[peak_bins]
        shared = pd.DataFrame(dict(unit_index=ids, unit_id=units.iloc[ids].id.to_numpy(),
                                   onset_zscore=onset, extremum_zscore=peaks,
                                   extremum_time_s=times[peak_bins], slope_zscore_per_s=slopes,
                                   supported_conditions=np.isfinite(values[:, ids]).all(axis=-1).sum(axis=0)))
        shared = shared.sort_values(['slope_zscore_per_s', 'unit_id'], ascending=[False, True])
        assert np.isfinite(slopes).all() and shared.unit_id.is_unique
    shared['row_rank'] = np.arange(1, len(shared) + 1)
    limit = float(cfg.zscore_limit)
    baseline = None
    if baseline_relative:
        baseline = bout_baseline_rates(cfg, units, ids, edges, raw_rates)
        # Identical trials and weights make this equal to averaging (trial rate - trial baseline).
        values = raw_rates - baseline[:, :, None]
        np.testing.assert_array_equal(np.isfinite(values[:, ids]), np.isfinite(raw_rates[:, ids]))
        limit = float(np.nanquantile(np.abs(values[:, ids]), float(cfg.baseline_color_quantile)))
        limit = max(limit, np.finfo(float).eps)
        print(f'Baseline-relative color limits: ±{limit:.3f} Hz (99th percentile of absolute change)')
    # Signed log scaling retains negative changes and a linear region around zero.
    norm = (SymLogNorm(linthresh=float(cfg.baseline_log_linthresh_hz),
                       vmin=-limit, vmax=limit, base=10)
            if baseline_relative else Normalize(vmin=-limit, vmax=limit))
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    retained = []
    panel_conditions = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
    for condition, ax in zip(panel_conditions, axes.ravel()):
        index = CONDITIONS.index(condition)
        support = order.loc[order.condition.eq(condition), ['unit_index', 'trials', 'bouts']]
        rows = shared.merge(support, on='unit_index', how='left', validate='one_to_one')
        rows['condition'] = condition
        np.testing.assert_array_equal(rows.unit_index, shared.unit_index)
        rows['drift_ptp'] = metadata.drift_ptp.to_numpy()[rows.unit_index]
        rows['default_qc'] = passing_qc[rows.unit_index]
        if baseline_relative:
            rows['baseline_rate_hz'] = baseline[index, rows.unit_index]
        retained.append(rows)
        cmap = plt.get_cmap('RdBu_r').copy()
        cmap.set_bad('#dddddd')
        image = ax.imshow(values[index, rows.unit_index], aspect='auto',
                          interpolation='nearest', cmap=cmap,
                          norm=norm,
                          extent=[edges[0], edges[-1], len(rows), 0])
        ax.axvline(0, color='black', lw=1.6, ls='--')
        ax.set(yticks=[], xlim=(edges[0], edges[-1]),
               xticks=np.arange(-.5, 3.01, .5),
               title=condition.replace('_', ' · ').upper())
        ax.title.set_fontsize(16)
        ax.tick_params(labelsize=12)
    ticks = np.arange(-.5, 3.01, .5)
    axes[1, 0].set_xticks(ticks, labels=[
        '0' if value == 0 else f'{value:.1f}' for value in ticks])
    fig.suptitle('Trial-averaged firing differences', fontsize=24, y=.98)
    fig.supylabel('Neurons', fontsize=27, x=.025)
    fig.supxlabel('Time from licking-bout onset (s)', fontsize=22.5, x=.48, y=.02)
    fig.subplots_adjust(left=.08, right=.87, top=.89, bottom=.14, hspace=.12, wspace=.15)
    cax = fig.add_axes([.91, .25, .017, .46])
    bar = fig.colorbar(image, cax=cax, extend='both')
    bar.set_label('Rate minus baseline (Hz - log)' if baseline_relative else 'Rate (row z-scored)', fontsize=18)
    bar.ax.tick_params(labelsize=12)
    destination = output / 'finite_drift'
    destination.mkdir(exist_ok=True)
    stem = 'bout_onset_trial_psth_baseline_relative' if baseline_relative else 'bout_onset_trial_psth_shared_slope_order'
    pd.concat(retained, ignore_index=True).to_csv(destination / f'{stem}_rows.csv', index=False)
    path = destination / f'{stem}.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f'Retained {keep.sum()}/{len(units)} neurons with finite drift_ptp and default_qc == True '
          f'({finite_drift.sum()} have finite drift_ptp before QC filtering).')
    print(pd.concat(retained).groupby('condition').size().to_string())
    print(path)


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    units = pd.read_csv(source / 'units.csv')
    events = pd.read_csv(source / 'psth_bout_events.csv').set_index('event_index')
    selected = pd.read_csv(source / 'psth_selected_unit_bouts.csv')
    if selected.empty or selected.duplicated(['condition', 'unit_index', 'event_index']).any():
        raise ValueError('Expected nonempty, unique saved neuron/bout selections')
    matched = events.loc[selected.event_index]
    np.testing.assert_array_equal(matched.condition, selected.condition)
    np.testing.assert_array_equal(matched.trial_index, selected.trial_index)
    np.testing.assert_array_equal(units.iloc[selected.unit_index].id, selected.unit_id)
    if not set(selected.condition).issubset(CONDITIONS):
        raise ValueError('Unrecognized trial condition in saved selections')

    dt = float(cfg.bin_size_s)
    before, after = float(cfg.before_s), float(cfg.after_s)
    if not np.isfinite([dt, before, after]).all() or min(dt, before, after) <= 0:
        raise ValueError('Bin size and window durations must be positive and finite')
    bins = int(round((before + after) / dt))
    if not np.isclose(bins * dt, before + after):
        raise ValueError('The peri-event window must contain an integer number of bins')
    edges = np.linspace(-before, after, bins + 1)
    offsets = (edges[:-1] + edges[1:]) / 2
    rates = np.full((len(CONDITIONS), len(units), bins), np.nan)
    support = []
    print(f'Recomputing bout responses: {dt * 1000:g}-ms bins, no smoothing', flush=True)
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        for unit_index, part in selected.groupby('unit_index', sort=True):
            spikes = recording.spikes(int(units.iloc[unit_index].source_unit_row)) - origin
            if np.any(np.diff(spikes) < 0):
                raise ValueError(f'Unsorted spike times for unit {units.iloc[unit_index].id}')
            for condition, rows in part.groupby('condition', sort=False):
                onsets = events.loc[rows.event_index, 'onset_s'].to_numpy()
                counts = np.diff(np.searchsorted(spikes, onsets[:, None] + edges, side='left'), axis=1)
                trials, trial_indices = np.unique(rows.trial_index, return_inverse=True)
                trial_counts = np.zeros((len(trials), bins), dtype=float)
                np.add.at(trial_counts, trial_indices, counts)
                trial_rates = trial_counts / np.bincount(trial_indices)[:, None] / dt
                rates[CONDITIONS.index(condition), unit_index] = trial_rates.mean(axis=0)
                support.append(dict(condition=condition, unit_index=unit_index,
                                    unit_id=int(units.iloc[unit_index].id),
                                    trials=len(trials), bouts=len(rows)))
    support = pd.DataFrame(support)
    original = pd.read_csv(source / 'psth_unit_support.csv')
    keys = ['condition', 'unit_index', 'unit_id']
    pd.testing.assert_frame_equal(
        support.set_index(keys)[['trials', 'bouts']].sort_index(),
        original.set_index(keys)[['trials', 'bouts']].sort_index(), check_dtype=False)
    defined = np.isfinite(rates).all(axis=-1)
    centered = rates[defined] - rates[defined].mean(axis=-1, keepdims=True)
    scale = rates[defined].std(axis=-1, keepdims=True)
    zscores = np.full_like(rates, np.nan)
    zscores[defined] = np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 1e-9)

    names = ['CP', 'ACB', 'D1', 'D2', 'Unlabeled']
    colors = ['#c99419', '#334b62', '#7b3294', '#008837', '#bdbdbd']
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), sharex=True)
    row_tables = []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for condition_index, (condition, ax) in enumerate(zip(CONDITIONS, axes.ravel())):
            rows = support.loc[support.condition.eq(condition)].sort_values('unit_id').copy()
            ids = rows.unit_index.to_numpy()
            if not len(ids):
                raise ValueError(f'No supported units for {condition}')
            curves = zscores[condition_index, ids]
            norms = np.linalg.norm(curves, axis=1, keepdims=True)
            normalized = np.divide(curves, norms, out=np.zeros_like(curves), where=norms > 1e-9)
            distance = np.clip(1 - normalized @ normalized.T, 0, 2)
            distance = (distance + distance.T) / 2
            np.fill_diagonal(distance, 0)
            # Use the hierarchy only to find an ordering; do not partition rows into groups.
            order = (leaves_list(linkage(squareform(distance, checks=False), method='average',
                                        optimal_ordering=True)) if len(ids) > 1 else np.array([0]))
            rows = rows.iloc[order].copy()
            ids = rows.unit_index.to_numpy()
            rows['row_rank'] = np.arange(1, len(ids) + 1)
            rows['region'] = units.iloc[ids].ccf_acronym.to_numpy()
            rows['cell_label'] = units.iloc[ids].label.to_numpy()
            row_tables.append(rows)
            for position, column, labels, palette in [(-.08, 'region', names[:2], colors[:2]),
                                                       (-.045, 'cell_label', names[2:], colors[2:])]:
                codes = rows[column].map({name: i for i, name in enumerate(labels)})
                if codes.isna().any():
                    raise ValueError(f'Unexpected {column} annotation')
                strip = ax.inset_axes([position, 0, .025, 1])
                strip.imshow(codes.to_numpy()[:, None], aspect='auto', interpolation='nearest',
                             cmap=ListedColormap(palette), vmin=-.5, vmax=len(labels) - .5,
                             extent=[0, 1, len(ids), 0])
                strip.set_axis_off()
            image = ax.imshow(zscores[condition_index, ids], aspect='auto', interpolation='nearest',
                              cmap='RdBu_r', vmin=-float(cfg.zscore_limit), vmax=float(cfg.zscore_limit),
                              extent=[edges[0], edges[-1], len(ids), 0])
            ax.axvline(0, color='black', lw=.8, ls='--')
            ax.set(yticks=[], xlim=(-before, after),
                   xticks=np.arange(np.ceil(-before * 2), np.floor(after * 2) + 1) / 2,
                   xlabel='Time from licking-bout onset (s)', ylabel='Units ordered by response shape',
                   title=f'{condition.replace("_", " · ").upper()}\n'
                         f'{len(ids)} units · median {rows.trials.median():g} trials/unit')
            ax.yaxis.labelpad = 40
    fig.suptitle('Trial-averaged firing around licking-bout onset', fontsize=18)
    fig.legend(handles=[Patch(facecolor=color, label=name) for name, color in zip(names, colors)],
               loc='upper center', bbox_to_anchor=(.5, .95), ncol=5, frameon=False,
               title='Row annotations: region (outer strip) · cell label (inner strip)')
    fig.subplots_adjust(left=.12, right=.87, top=.85, bottom=.13, hspace=.3, wspace=.4)
    color_axis = fig.add_axes([.91, .26, .017, .48])
    fig.colorbar(image, cax=color_axis, label='Within-row z-score of trial-averaged firing rate', extend='both')
    fig.text(.09, .035, f'{dt * 1000:g}-ms bins · No smoothing · Response-shape ordering computed independently in each panel.\n'
             'Bout responses averaged within trials, then trials equally weighted. Colors standardized across time within each row.', fontsize=10)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/bout_onset_trial_psth.npz', mean_rate_hz=rates,
                        row_zscore=zscores, offsets_s=offsets, bin_edges_s=edges)
    pd.concat(row_tables, ignore_index=True).to_csv(output / 'psth_row_order.csv', index=False)
    path = output / 'bout_onset_trial_psth_shape_ordered_20ms.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(support.groupby('condition').agg(units=('unit_id', 'size'), median_trials=('trials', 'median')).to_string())
    print(f'Saved {path}')
