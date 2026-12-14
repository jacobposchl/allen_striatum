"""Peak firing latency of locally averaged responses around actual bout events."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.bout_event_correlations import CONDITIONS, average_bouts, plot


def peak_timing(curves, offsets):
    """Locate the highest contiguous plateau; flat or separately tied peaks are undefined."""
    highest = curves.max(axis=-1)
    tied = np.isclose(curves, highest[..., None], rtol=1e-8, atol=1e-10)
    first = tied.argmax(axis=-1)
    last = len(offsets) - 1 - tied[..., ::-1].argmax(axis=-1)
    valid = (np.isfinite(curves).all(axis=-1) & (np.ptp(curves, axis=-1) > 1e-10)
             & (highest > 0) & (tied.sum(axis=-1) == last - first + 1))
    latency = np.where(valid, (offsets[first] + offsets[last]) / 2, np.nan)
    boundary = valid & ((first == 0) | (last == len(offsets) - 1))
    return latency, boundary


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    units = pd.read_csv(source / 'units.csv')
    events = pd.read_csv(resolve(cfg.bout_events))
    row_order = pd.read_csv(resolve(cfg.row_order))
    if units.id.duplicated().any() or set(units.id) != set(row_order.id):
        raise ValueError('Population and prior row order must match')
    if events.empty or events.event_index.duplicated().any():
        raise ValueError('Expected unique, nonempty bout events')
    order = pd.Index(units.id).get_indexer(row_order.id)
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    if min(dt, sigma, int(cfg.rolling_trials), int(cfg.minimum_trials)) <= 0:
        raise ValueError('Binning, smoothing and trial support must be positive')
    if cfg.minimum_trials > cfg.rolling_trials or cfg.response_start_s >= cfg.response_stop_s:
        raise ValueError('Invalid window settings')
    margin = np.ceil(4 * sigma / dt) * dt
    start, stop = float(cfg.response_start_s) - margin, float(cfg.response_stop_s) + margin
    bins = int(round((stop - start) / dt))
    if not np.isclose(bins * dt, stop - start):
        raise ValueError('Bin size must divide the padded interval')
    edges = np.linspace(start, stop, bins + 1)
    offsets = (edges[:-1] + edges[1:]) / 2
    search = (offsets >= cfg.response_start_s) & (offsets < cfg.response_stop_s)
    search_offsets = offsets[search]
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        anchors = events[['onset_s', 'offset_s']].to_numpy()
        covered = np.zeros(anchors.shape, bool)
        for lower, upper in bounds:
            covered |= (anchors + start >= lower) & (anchors + stop <= upper)
        paired = covered.all(axis=1)
        excluded = events.loc[~paired].copy()
        events = events.loc[paired].reset_index(drop=True)
        anchors = anchors[paired]
        trials = events.groupby('trial_index').agg(onset_s=('onset_s', 'min'),
            condition=('condition', 'first'), bouts=('onset_s', 'size')).reset_index()
        trials = trials.sort_values('onset_s').reset_index(drop=True)
        trials['condition_trial'] = trials.groupby('condition').cumcount() + 1
        event_trials = pd.Series(trials.index, index=trials.trial_index).loc[events.trial_index].to_numpy()
        rates_by_trial = np.empty((len(trials), len(units), 2, search.sum()), dtype=np.float32)
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id, units.id)
        event_edges = anchors[..., None] + edges
        print(f'{len(units)} units; {len(trials)} trials; {len(events)} matched bouts; '
              f'{len(excluded)} additional bouts excluded for paired coverage', flush=True)
        for unit_index, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row)) - origin
            if np.any(np.diff(spikes) < 0):
                raise ValueError('Spike times must be sorted')
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=-1)
            smoothed = gaussian_filter1d(counts / dt, sigma / dt, axis=-1, mode='constant', truncate=4)
            rates_by_trial[:, unit_index] = average_bouts(smoothed[..., search], event_trials, trials.bouts.to_numpy())
            if (unit_index + 1) % 80 == 0 or unit_index + 1 == len(units):
                print(f'Processed {unit_index + 1}/{len(units)} units', flush=True)
    if cfg.get('ordering_trials') is not None:
        ordering_trials = int(cfg.ordering_trials)
        if not 2 <= ordering_trials <= len(trials):
            raise ValueError('Invalid initial peak ordering window')
        initial_profile = rates_by_trial[:ordering_trials, :, 0].mean(axis=0, dtype=np.float64)
        initial_peak, _ = peak_timing(initial_profile, search_offsets)
        order = np.argsort(initial_peak, kind='stable')
        row_order = units.iloc[order][['id', 'source_unit_row', 'ccf_acronym', 'label']].copy()
        row_order.insert(0, 'row_rank', np.arange(1, len(units) + 1))
        row_order['initial_onset_peak_s'] = initial_peak[order]
    trial_counts = np.array([trials.condition.eq(condition).sum() for condition in CONDITIONS])
    latency = np.full((4, len(units), trial_counts.max(), 2), np.nan)
    boundary = np.zeros(latency.shape, dtype=bool)
    profiles = np.full(latency.shape + (search.sum(),), np.nan, dtype=np.float32)
    support = []
    before = int(cfg.rolling_trials) // 2
    after = int(cfg.rolling_trials) - before - 1
    for c, condition in enumerate(CONDITIONS):
        selected = np.flatnonzero(trials.condition.eq(condition))
        for rank in range(len(selected)):
            lower, upper = max(0, rank - before), min(len(selected), rank + after + 1)
            local = selected[lower:upper]
            support.append(dict(condition=condition, condition_trial=rank + 1, trials=len(local),
                first_trial_rank=lower + 1, last_trial_rank=upper,
                first_min=trials.onset_s.iloc[local[0]] / 60, last_min=trials.onset_s.iloc[local[-1]] / 60))
            if len(local) < cfg.minimum_trials:
                continue
            mean = rates_by_trial[local].mean(axis=0, dtype=np.float64)
            latency[c, :, rank], boundary[c, :, rank] = peak_timing(mean, search_offsets)
            profiles[c, :, rank] = mean
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/peak_timing.npz', latency_s=latency, boundary_peak=boundary,
        local_rate_hz=profiles, trial_rate_hz=rates_by_trial, offsets_s=search_offsets,
        trial_counts=trial_counts, row_order=order, unit_ids=units.id.to_numpy(),
        conditions=np.array(CONDITIONS), event_types=np.array(['onset', 'offset']))
    events.to_csv(output / 'included_bouts.csv', index=False)
    excluded.to_csv(output / 'excluded_bouts.csv', index=False)
    trials.to_csv(output / 'trials.csv', index=False)
    row_order.to_csv(output / 'row_order.csv', index=False)
    pd.DataFrame(support).to_csv(output / 'window_support.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    summaries = []
    for c, condition in enumerate(CONDITIONS):
        for u, unit in units.iterrows():
            for e, event in enumerate(['onset', 'offset']):
                values = latency[c, u, :trial_counts[c], e]
                finite = values[np.isfinite(values)]
                summaries.append(dict(unit_id=unit.id, region=unit.ccf_acronym, label=unit.label,
                    condition=condition, event=event, defined_windows=len(finite),
                    median_peak_time_s=np.median(finite) if len(finite) else np.nan,
                    boundary_peak_windows=int(boundary[c, u, :trial_counts[c], e].sum())))
    pd.DataFrame(summaries).to_csv(output / 'unit_peak_timing_summary.csv', index=False)
    (output / 'methods.txt').write_text(
        'Peak firing time around lick-bout onset and offset\n\n'
        'Uses the same 318 CP/ACB units and retained bouts as the correlation analysis. '
        f'Neuron order uses onset peak timing in the first {cfg.get("ordering_trials", "configured")} pooled trials. '
        'Require observed +/-0.9 s around both actual onset and actual offset.\n'
        '100 ms spike-count bins; Gaussian temporal smoothing sigma=100 ms with 400 ms observed padding. '
        f'Average multiple bouts within each trial, then equally average {cfg.rolling_trials} consecutive same-condition trials '
        f'({before} before, current, {after} after). Edge windows truncate, minimum {cfg.minimum_trials} trials.\n'
        'Locate the maximum firing rate within -0.5 to +0.5 s for each event alignment separately. '
        'Reported times are bin centers (-0.45, -0.35, ..., +0.45 s), with no sub-bin interpolation. '
        'Use the midpoint for a contiguous maximum plateau; separately tied maxima and flat profiles are undefined.\n'
        'Colors represent seconds relative to the event, not correlation strength or firing amplitude. '
        'No baseline subtraction, z-scoring, lag optimization, or significance filtering. '
        'This describes the time of highest firing, not the time of strongest suppression.\n'
        'Boundary maxima do not establish a local peak: firing may peak outside the search interval. '
        'Sparse or weakly modulated responses can have unstable peak times. '
        'boundary_peak and local_rate_hz are saved for checking these cases and trying alternative timing summaries.\n')
    for e in range(2):
        print(plot(cfg, units, order, latency, trial_counts, .5, e, measure='peak_time'), flush=True)
        total = sum(len(units) * n for n in trial_counts)
        defined = sum(np.isfinite(latency[c, :, :n, e]).sum() for c, n in enumerate(trial_counts))
        edge_count = sum(boundary[c, :, :n, e].sum() for c, n in enumerate(trial_counts))
        print(f'{["Onset", "Offset"][e]}: {defined/total:.1%} defined; '
              f'{edge_count/max(defined,1):.1%} of defined maxima touch search boundary', flush=True)


def standardize_peak_times(latency):
    """Standardize finite trial-window latencies separately for each displayed row.

    Constant rows with at least two values display zero; missing values remain
    missing. A single finite value is insufficient to characterize variation.
    """
    finite = np.isfinite(latency)
    count = finite.sum(axis=2, keepdims=True)
    mean = np.divide(np.where(finite, latency, 0).sum(axis=2, keepdims=True), count,
                     out=np.full(count.shape, np.nan, dtype=float), where=count > 0)
    centered = np.where(finite, latency - mean, 0)
    variance = np.divide((centered ** 2).sum(axis=2, keepdims=True), count,
                         out=np.full(count.shape, np.nan, dtype=float), where=count > 0)
    sd = np.sqrt(variance)
    zscore = np.divide(centered, sd, out=np.full_like(latency, np.nan),
                       where=finite & (count >= 2) & (sd > 1e-12))
    zscore = np.where(finite & (count >= 2) & (sd <= 1e-12), 0., zscore)
    return zscore, mean.squeeze(2), sd.squeeze(2), count.squeeze(2)


def plot_row_zscores(cfg):
    """Replot cached peak latencies with one early-onset ordering across all panels."""
    output = resolve(cfg.output)
    with np.load(output / 'cache/peak_timing.npz') as data:
        latency = data['latency_s']
        rates = data['trial_rate_hz']
        offsets = data['offsets_s']
        trial_counts = data['trial_counts']
        unit_ids = data['unit_ids']
    trials = pd.read_csv(output / 'trials.csv')
    units = pd.read_csv(resolve(cfg.source) / 'units.csv')
    np.testing.assert_array_equal(units.id, unit_ids)
    if not trials.onset_s.is_monotonic_increasing:
        raise ValueError('Ordering requires chronological trial data')
    ordering_trials = int(cfg.ordering_trials)
    cap = float(cfg.row_z_color_limit)
    if not 2 <= ordering_trials <= len(trials) or cap <= 0:
        raise ValueError('Invalid initial ordering window or color limit')
    # One reference across conditions avoids choosing a different neuron order in every panel.
    initial_profile = rates[:ordering_trials, :, 0].mean(axis=0, dtype=np.float64)
    initial_peak, _ = peak_timing(initial_profile, offsets)
    order = np.argsort(initial_peak, kind='stable')
    zscore, mean, sd, count = standardize_peak_times(latency)
    np.savez_compressed(output / 'cache/peak_timing_row_z.npz', zscore=zscore,
        mean_latency_s=mean, sd_latency_s=sd, finite_windows=count, row_order=order,
        unit_ids=unit_ids, trial_counts=trial_counts, initial_onset_peak_s=initial_peak,
        ordering_trial_ids=trials.trial_index.iloc[:ordering_trials].to_numpy(),
        ordering_onset_profile_hz=initial_profile, color_limit=cap)
    ordered = units.iloc[order][['id', 'source_unit_row', 'ccf_acronym', 'label']].copy()
    ordered.insert(0, 'row_rank', np.arange(1, len(units) + 1))
    ordered['initial_onset_peak_s'] = initial_peak[order]
    ordered.to_csv(output / 'row_zscore_order.csv', index=False)
    rows = []
    for c, condition in enumerate(CONDITIONS):
        for u, unit_id in enumerate(unit_ids):
            for e, event in enumerate(['onset', 'offset']):
                rows.append(dict(unit_id=unit_id, condition=condition, event=event,
                    mean_latency_s=mean[c,u,e], sd_latency_s=sd[c,u,e], finite_windows=count[c,u,e],
                    constant_timing=bool(count[c,u,e] >= 2 and sd[c,u,e] <= 1e-12)))
    pd.DataFrame(rows).to_csv(output / 'row_zscore_normalization.csv', index=False)
    OmegaConf.save(cfg, output / 'row_zscore_config.yaml')
    (output / 'row_zscore_methods.txt').write_text(
        'Row-standardized peak timing\n\n'
        f'One neuron order for all eight panels: ascending peak firing time of the onset-aligned profile '
        f'averaged over the first {ordering_trials} chronological trials pooled across conditions. '
        'Undefined initial peaks go last; tied peaks preserve source order.\n'
        'For each unit, condition, and event separately, subtract the mean finite peak latency '
        'across displayed trial windows and divide by its population standard deviation (ddof=0). '
        'No changes to the underlying peak estimates, temporal bins, or 20-trial averaging.\n'
        'Defined constant rows display zero (white) by convention; their mathematical z-score is undefined. '
        'Rows with fewer than two finite estimates and originally undefined estimates remain NaN (gray).\n'
        f'Colors use a shared linear range of +/-{cap:g} z; larger magnitudes saturate at the endpoints. '
        'Blue means earlier than that row\'s mean; red means later, not before/after the actual event. '
        'Row normalization removes differences in absolute timing and shift magnitude across neurons.\n')
    finite = zscore[np.isfinite(zscore)]
    print(f'Order: first {ordering_trials} pooled trials; {np.isfinite(initial_peak).sum()} defined initial peaks; '
          f'{np.mean(abs(finite) > cap):.2%} of displayed values exceed color limits', flush=True)
    for e in range(2):
        print(plot(cfg, units, order, zscore, trial_counts, cap, e, measure='peak_time_z'), flush=True)


def timing_variance_order(latency):
    """Rank within-condition timing variance, equally weighting conditions and events."""
    _, _, sd, count = standardize_peak_times(latency)
    variance = np.where(count >= 2, sd ** 2, np.nan)
    available = np.isfinite(variance).sum(axis=(0, 2))
    score = np.divide(np.nansum(variance, axis=(0, 2)), available,
                      out=np.full(latency.shape[1], np.nan), where=available > 0)
    order = np.argsort(-score, kind='stable')
    return order, score, variance, count


def plot_ordered_peak_times(cfg, ordering='variance'):
    output = resolve(cfg.output)
    with np.load(output / 'cache/peak_timing.npz') as data:
        latency, trial_counts, unit_ids = data['latency_s'], data['trial_counts'], data['unit_ids']
    units = pd.read_csv(resolve(cfg.source) / 'units.csv')
    np.testing.assert_array_equal(units.id, unit_ids)
    trials = pd.read_csv(output / 'trials.csv')
    with Recording(cfg.recording) as recording:
        audited, _ = audit_trials(recording)
    reward_probabilities = {}
    for c, condition in enumerate(CONDITIONS):
        selected = trials.loc[trials.condition.eq(condition)]
        if len(selected) != trial_counts[c] or not selected.condition_trial.eq(np.arange(1, len(selected)+1)).all():
            raise ValueError('Trial metadata do not match cached heatmap columns')
        matched = audited.loc[selected.trial_index]
        left = condition.startswith('left_')
        if not matched.usable.all() or not matched.animal_response.eq(0 if left else 1).all():
            raise ValueError('Choice mismatch when mapping reward probabilities')
        if not matched.rewarded.eq(condition.endswith('_reward')).all():
            raise ValueError('Outcome mismatch when mapping reward probabilities')
        field = 'reward_probabilityL' if left else 'reward_probabilityR'
        reward_probabilities[condition] = matched[field].to_numpy(dtype=float)
    if ordering == 'dorsoventral':
        coordinates = pd.to_numeric(units.ccf_dv, errors='coerce').to_numpy()
        if not np.isfinite(coordinates).all():
            raise ValueError('All neurons need finite CCF dorsal-ventral coordinates')
        order = np.argsort(coordinates, kind='stable')
        ordered = units.iloc[order][['id', 'source_unit_row', 'ccf_acronym', 'label', 'ccf_dv']].copy()
        ordered.insert(0, 'row_rank', np.arange(1, len(units)+1))
        if not ordered.ccf_dv.is_monotonic_increasing or len(np.unique(order)) != len(units):
            raise ValueError('Invalid dorsal-to-ventral ordering')
        ordered.to_csv(output / 'dorsoventral_row_order.csv', index=False)
        (output / 'dorsoventral_order_methods.txt').write_text(
            'Rows ordered by ascending CCF dorsal-ventral coordinate (ccf_dv, micrometers): '
            'dorsal at top, ventral at bottom. Coordinate ties retain source unit order. '
            'All 318 CP/ACB units retained with identical row order across conditions. '
            'Uses the existing raw offset peak latencies, five-trial windows, and shared linear '
            'color scale; no recomputation or normalization of peak timing. '
            'Choice-specific reward-probability strips retain their original trial mapping.\n')
        print(plot(cfg, units, order, latency, trial_counts, .5, 1, measure='peak_time_dv',
                   reward_probabilities=reward_probabilities), flush=True)
        return
    if ordering != 'variance':
        raise ValueError('Ordering must be variance or dorsoventral')
    order, score, variance, count = timing_variance_order(latency)
    ordered = units.iloc[order][['id', 'source_unit_row', 'ccf_acronym', 'label']].copy()
    ordered.insert(0, 'row_rank', np.arange(1, len(units) + 1))
    ordered['mean_within_condition_variance_s2'] = score[order]
    for c, condition in enumerate(CONDITIONS):
        for e, event in enumerate(['onset', 'offset']):
            ordered[f'{condition}_{event}_variance_s2'] = variance[c, order, e]
            ordered[f'{condition}_{event}_defined_windows'] = count[c, order, e]
    ordered.to_csv(output / 'variance_row_order.csv', index=False)
    (output / 'variance_order_methods.txt').write_text(
        'Uses cached peak latency estimates without changing data, trial windows, or colors.\n'
        'For each neuron, compute variance (ddof=0) of finite peak latencies across windows, '
        'separately for each of four conditions and two event alignments. Require at least two '
        'finite estimates per series. Average available variances with equal weight. '
        'Sort descending; undefined scores last; ties retain source order. '
        'One order for both figures and all condition panels.\n'
        'This measures timing dispersion, not specifically sign crossings or monotonic drift. '
        'Condition mean differences do not inflate this score. Missing windows are omitted, '
        'and counts are supplied in variance_row_order.csv. Sparse responses and boundary '
        'maxima may increase variance; this is descriptive, not a significance test.\n'
        'Strips below each panel show the scheduled reward probability for the chosen side '
        'of each displayed central trial (reward_probabilityL/R), mapped by original trial index. '
        'These probabilities are unsmoothed and are not the observed reward outcome or a five-trial average.\n')
    for e in range(2):
        print(plot(cfg, units, order, latency, trial_counts, .5, e, measure='peak_time_variance',
                   reward_probabilities=reward_probabilities), flush=True)
