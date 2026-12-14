"""Within-bout minus pre-bout firing rates pooled within each outcome."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials

OUTCOMES = ['reward', 'omission']


def interval_counts(spikes, boundaries):
    """Count [cue, onset) and [onset, offset); a boundary spike is counted once."""
    spikes = np.asarray(spikes)
    boundaries = np.asarray(boundaries)
    if (spikes.ndim != 1 or not np.isfinite(spikes).all()
            or np.any(np.diff(spikes) < 0)):
        raise ValueError('Expected finite sorted spike timestamps')
    if (boundaries.ndim != 2 or boundaries.shape[1] != 3
            or not np.isfinite(boundaries).all() or np.any(np.diff(boundaries, axis=1) < 0)):
        raise ValueError('Expected ordered cue, onset, offset boundaries')
    return np.diff(np.searchsorted(spikes, boundaries, side='left'), axis=1)


def pooled_rate_difference(before, during, durations, outcomes, window):
    """Return bout-minus-pre-bout differences and both pooled rates in Hz.

    Durations has columns cue-to-onset and onset-to-offset, in seconds. Each
    rate is summed spikes / summed duration within a centered same-outcome
    window. Zero spikes give a valid zero rate; zero total duration is missing.
    Missing intervals propagate. Groups retain input order without skipping trials.
    """
    before, during = np.asarray(before, dtype=float), np.asarray(during, dtype=float)
    outcomes = np.asarray(outcomes)
    durations = np.asarray(durations, dtype=float)
    if (before.ndim != 2 or before.shape != during.shape or len(outcomes) != len(before)
            or window < 1 or int(window) != window or window % 2 != 1
            or not set(outcomes).issubset(OUTCOMES)):
        raise ValueError('Expected matching trial-by-neuron counts and an odd positive window')
    if np.any(before < 0) or np.any(during < 0) or np.isinf(before).any() or np.isinf(during).any():
        raise ValueError('Counts must be nonnegative or missing')
    if (durations.shape != (len(before), 2) or np.any(durations < 0)
            or np.isinf(durations).any()):
        raise ValueError('Expected two nonnegative or missing interval durations per trial')
    window = int(window)
    difference = np.full_like(before, np.nan)
    before_rate = np.full_like(before, np.nan)
    during_rate = np.full_like(before, np.nan)
    half = window // 2
    for outcome in OUTCOMES:
        indices = np.flatnonzero(outcomes == outcome)
        if len(indices) < window:
            raise ValueError(f'Insufficient {outcome} trials for a full window')
        for center in range(half, len(indices) - half):
            selected = indices[center-half:center+half+1]
            total_durations = durations[selected].sum(axis=0)
            if not np.isfinite(total_durations).all() or np.any(total_durations <= 0):
                continue
            current = indices[center]
            before_rate[current] = before[selected].sum(axis=0) / total_durations[0]
            during_rate[current] = during[selected].sum(axis=0) / total_durations[1]
            difference[current] = during_rate[current] - before_rate[current]
    return difference, before_rate, during_rate


def select_trial_boundaries(recording, trials, gap):
    """Recover the actual offset of the first bout in each original figure trial."""
    trials = trials.copy()
    origin = float(recording.info['origin_s'])
    audited, _ = audit_trials(recording)
    matched = audited.set_index('stored_trial_index').loc[trials.trial_index]
    expected = np.where(matched.animal_response.eq(0), 'left_', 'right_')
    expected = np.char.add(expected, np.where(matched.rewarded.eq(1), 'reward', 'omission'))
    if not matched.usable.all() or not np.array_equal(expected, trials.condition):
        raise ValueError('Original trial conditions do not match the recording')
    contacts = np.sort(np.r_[recording.events('left_lick'), recording.events('right_lick')]) - origin
    if not len(contacts) or not np.isfinite(contacts).all() or not np.isfinite(gap) or gap <= 0:
        raise ValueError('Expected lick timestamps and a positive bout gap')
    starts = np.flatnonzero(np.r_[True, np.diff(contacts) > gap])
    ends = np.r_[starts[1:] - 1, len(contacts) - 1]
    onsets = contacts[starts]
    indices = np.clip(np.searchsorted(onsets, trials.onset_s), 0, len(onsets)-1)
    previous = np.maximum(indices-1, 0)
    indices = np.where(abs(onsets[previous] - trials.onset_s.to_numpy()) <
                       abs(onsets[indices] - trials.onset_s.to_numpy()), previous, indices)
    if not np.allclose(onsets[indices], trials.onset_s, rtol=0, atol=1e-8):
        raise ValueError('Original onset times do not match detected bouts')
    trials['cue_s'] = matched.goCue_start_time.to_numpy()
    trials['onset_s'] = onsets[indices]
    trials['offset_s'] = contacts[ends[indices]]
    trials['cue_to_onset_s'] = trials.onset_s - trials.cue_s
    trials['bout_duration_s'] = trials.offset_s - trials.onset_s
    covered = np.zeros(len(trials), dtype=bool)
    for low, high in recording.intervals('behavior') - origin:
        covered |= ((np.minimum(trials.cue_s, trials.onset_s-gap) >= low)
                    & (trials.offset_s+gap <= high))
    cues = np.sort(audited.goCue_start_time.dropna().to_numpy())
    next_indices = np.searchsorted(cues, trials.cue_s, side='right')
    next_cues = np.r_[cues, np.inf][next_indices]
    trials['status'] = np.select(
        [trials.cue_to_onset_s < 0, trials.bout_duration_s < 0,
         trials.offset_s >= next_cues, ~covered],
        ['onset_before_cue', 'offset_before_onset', 'crosses_next_cue', 'incomplete_coverage'],
        default='included')
    trials['outcome'] = trials.condition.str.split('_').str[-1]
    trials = trials.sort_values('cue_s', kind='stable').reset_index(drop=True)
    trials['outcome_trial'] = trials.groupby('outcome').cumcount()+1
    return trials


def row_zscore(values):
    """Standardize each neuron across all finite plotted windows, both outcomes.

    Input axes are trial, neuron. Constant observed rows are displayed as zero;
    missing windows remain missing. Use population standard deviation (ddof=0).
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or np.isinf(values).any():
        raise ValueError('Expected trial-by-neuron values with finite or missing entries')
    scores = np.full_like(values, np.nan)
    means = np.full(values.shape[1], np.nan)
    scales = np.full_like(means, np.nan)
    for neuron in range(values.shape[1]):
        finite = np.isfinite(values[:, neuron])
        samples = values[finite, neuron]
        if not len(samples):
            continue
        means[neuron] = samples.mean()
        scales[neuron] = samples.std() if np.ptp(samples) > 0 else 0.
        scores[finite, neuron] = ((samples-means[neuron])/scales[neuron]
                                  if scales[neuron] > 0 else 0.)
    return scores, means, scales


def plot(cfg, values, trials, rows, output):
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ValueError('No defined full-window firing-rate differences to plot')
    maximum = max(float(np.percentile(abs(finite), float(cfg.color_percentile))), 1e-12)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#9b9b9b')
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.8), sharey=True)
    half = int(cfg.rolling_trials)//2
    for ax, outcome in zip(axes, OUTCOMES):
        indices = np.flatnonzero(trials.outcome.eq(outcome))
        stop = len(indices)-half
        panel = values[indices[half:stop]].T
        image = ax.imshow(panel, aspect='auto', interpolation='nearest', cmap=cmap,
                          vmin=-maximum, vmax=maximum,
                          extent=[half+.5, stop+.5, len(panel)+.5, .5])
        ax.set(title=f'{outcome.upper()} · {len(indices)} trials', yticks=[],
               xticks=np.r_[half+1, np.arange(50, stop+1, 50)])
        ax.tick_params(labelsize=12)
    fig.subplots_adjust(left=.105, right=.855, top=.75, bottom=.18, wspace=.12)
    annotations = [
        (.065, 'cell_type', 'Type', {'D1': '#7b3294', 'D2': '#008837', 'Untagged': '#bdbdbd'}),
        (.083, 'region', 'Region', {'CP': '#c99419', 'ACB': '#334b62'}),
    ]
    for x, field, label, palette in annotations:
        codes = rows[field].map({name: i for i, name in enumerate(palette)})
        if len(codes) != values.shape[1] or codes.isna().any():
            raise ValueError(f'Unrecognized or misaligned neuron annotation: {field}')
        strip = fig.add_axes([x, .18, .012, .57], sharey=axes[0])
        strip.imshow(codes.to_numpy()[:, None], aspect='auto', interpolation='nearest',
                     cmap=ListedColormap(list(palette.values())), vmin=-.5, vmax=len(palette)-.5,
                     extent=[0, 1, len(rows)+.5, .5])
        strip.set_axis_off()
        strip.text(.5, 1.01, label, transform=strip.transAxes, rotation=90,
                   ha='center', va='bottom', fontsize=9)
        fig.legend(handles=[Patch(facecolor=color, label=name) for name, color in palette.items()],
                   loc='upper center', bbox_to_anchor=(.60 if field == 'cell_type' else .30, .815),
                   ncol=len(palette), frameon=False, fontsize=10, handlelength=1.2)
    fig.suptitle('Changes in bout preference · row Z-score', fontsize=23, y=.96)
    fig.text(.46, .895, 'Row Z-score of: firing rate during bout − firing rate from cue to bout onset',
             ha='center', fontsize=14)
    fig.text(.46, .845, f'{cfg.rolling_trials}-trial sliding windows · '
             'Choices pooled · Shared row order: overall preference, high → low',
             ha='center', fontsize=12)
    fig.supylabel('Neurons', x=.015, fontsize=17)
    fig.supxlabel('Trial within outcome — chronological (window center)', x=.46, y=.10, fontsize=15)
    cax = fig.add_axes([.88, .27, .018, .43])
    colorbar = fig.colorbar(image, cax=cax, extend='both')
    colorbar.set_label('Bout preference relative to neuron mean (Z-score)', fontsize=12, labelpad=12)
    fig.text(.46, .025, 'One mean and SD per neuron across reward + omission windows. '
             'Red: above its mean · Blue: below its mean · Constant rows: zero.\n'
             'Row order remains based on the overall firing-rate difference in Hz. '
             f'Colors capped at ±{maximum:.3g} ({cfg.color_percentile:g}th percentile of |Z|).',
             ha='center', fontsize=10, linespacing=1.6)
    path = output/'cue_bout_preference.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f'Saved {path}', flush=True)


def run(cfg):
    source, reference, output = map(resolve, [cfg.source, cfg.reference, cfg.output])
    window = int(cfg.rolling_trials)
    if window != cfg.rolling_trials or window < 1 or window % 2 != 1:
        raise ValueError('Rolling window must be an odd positive integer')
    if not 0 < float(cfg.color_percentile) <= 100:
        raise ValueError('Color percentile must be in (0, 100]')
    units = pd.read_csv(source/'units.csv')
    if not units.id.is_unique:
        raise ValueError('Expected unique source neuron IDs')
    trials = pd.read_csv(reference/'trials.csv')
    if not trials.trial_index.is_unique:
        raise ValueError('Expected one row per original trial')
    gap = float(OmegaConf.load(source/'config.yaml').bout_gap_s)
    with Recording(cfg.recording) as recording:
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id, units.id)
        trials = select_trial_boundaries(recording, trials, gap)
        included = trials.status.eq('included').to_numpy()
        boundaries = trials.loc[included, ['cue_s', 'onset_s', 'offset_s']].to_numpy()
        before = np.full((len(trials), len(units)), np.nan)
        during = np.full_like(before, np.nan)
        for unit, source_row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(source_row)) - recording.info['origin_s']
            counts = interval_counts(spikes, boundaries)
            before[included, unit], during[included, unit] = counts.T
    durations = trials[['cue_to_onset_s', 'bout_duration_s']].to_numpy()
    durations[~included] = np.nan
    difference, before_rate, during_rate = pooled_rate_difference(
        before, during, durations, trials.outcome, window)
    zscores, row_means, row_scales = row_zscore(difference)
    # Count each included trial once, pooling both outcomes and interval exposure.
    total_durations = durations[included].sum(axis=0)
    if not np.isfinite(total_durations).all() or np.any(total_durations <= 0):
        raise ValueError('Overall ordering requires positive exposure in both intervals')
    overall_before = before[included].sum(axis=0) / total_durations[0]
    overall_during = during[included].sum(axis=0) / total_durations[1]
    overall_preference = overall_during - overall_before
    if not np.isfinite(overall_preference).all():
        raise ValueError('Overall neuron preferences must be finite')
    order = np.argsort(-overall_preference, kind='stable')
    rows = pd.DataFrame({
        'row_rank': np.arange(1, len(units)+1), 'unit_id': units.id.to_numpy()[order],
        'region': units.ccf_acronym.to_numpy()[order],
        'cell_type': units.label.replace({'Unlabeled': 'Untagged'}).to_numpy()[order],
        'overall_pre_bout_rate_hz': overall_before[order],
        'overall_during_bout_rate_hz': overall_during[order],
        'overall_bout_preference_hz': overall_preference[order],
    })
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/bout_preference.npz', cue_to_onset_counts=before,
                        within_bout_counts=during, interval_durations_s=durations,
                        bout_preference_hz=difference,
                        bout_preference_z=zscores, row_mean_hz=row_means, row_std_hz=row_scales,
                        pooled_cue_to_onset_rate_hz=before_rate,
                        pooled_within_bout_rate_hz=during_rate,
                        unit_ids=units.id.to_numpy(), trial_indices=trials.trial_index.to_numpy(),
                        row_order=order)
    trials.to_csv(output/'trials.csv', index=False)
    rows.to_csv(output/'row_order.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    plot(cfg, zscores[:, order], trials, rows, output)
    print(f'{len(units)} neurons; trial selection: {trials.status.value_counts().to_dict()}', flush=True)
    for outcome in OUTCOMES:
        indices = np.flatnonzero(trials.outcome.eq(outcome))
        centers = indices[window//2:len(indices)-window//2]
        print(f'{outcome}: {len(indices)} trials; '
              f'{np.isfinite(difference[centers]).mean():.1%} of plotted differences defined', flush=True)
