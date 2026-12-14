"""Describe a selected population peak-timing transition without inferential claims."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.bout_event_peak_timing import peak_timing


def run(config, condition='left_reward', center=63, threshold=.2):
    cfg = OmegaConf.load(config)
    root = resolve(cfg.output)
    if cfg.rolling_trials != 5 or threshold <= 0:
        raise ValueError('This comparison requires five-trial windows and a positive threshold')
    with np.load(root / 'cache/peak_timing.npz') as cache:
        conditions = cache['conditions'].tolist()
        c = conditions.index(condition)
        n = int(cache['trial_counts'][c])
        latencies = cache['latency_s'][c, :, :n, 1]
        boundaries = cache['boundary_peak'][c, :, :n, 1]
        trial_rates = cache['trial_rate_hz'][:, :, 1].astype(float)
        offsets, unit_ids = cache['offsets_s'], cache['unit_ids']
    centers = np.array([center - 5, center, center + 5])
    if centers[0] < 3 or centers[-1] > n - 2:
        raise ValueError('All three windows must contain five trials')
    units = pd.read_csv(resolve(cfg.source) / 'units.csv')
    np.testing.assert_array_equal(units.id, unit_ids)
    trials = pd.read_csv(root / 'trials.csv')
    selected = np.flatnonzero(trials.condition.eq(condition))
    assert len(selected) == n
    condition_trials = trials.iloc[selected].reset_index(drop=True)
    window_indices = [selected[t - 3:t + 2] for t in centers]
    assert len(set(np.concatenate(window_indices))) == 15
    phase_rates = np.array([trial_rates[idx].mean(axis=0) for idx in window_indices])
    peaks, edge = peak_timing(phase_rates, offsets)
    np.testing.assert_allclose(peaks, latencies[:, centers - 1].T, atol=1e-7)
    np.testing.assert_array_equal(edge, boundaries[:, centers - 1].T)
    before, during, after = peaks
    valid = np.isfinite(before + during)
    cross = valid & (before > 0) & (during < 0)
    earlier = valid & (during - before <= -threshold + 1e-7)
    later = valid & (during - before >= threshold - 1e-7)
    interior = valid & ~edge[0] & ~edge[1]
    returned = cross & np.isfinite(after) & (after > 0)

    # Drop one trial from each window, retaining the original within-trial curves.
    omitted = np.array([[peak_timing(trial_rates[np.delete(idx, k)].mean(axis=0), offsets)[0]
                         for k in range(5)] for idx in window_indices[:2]])
    loo_defined = np.isfinite(omitted[0, :, None, :] + omitted[1, None, :, :])
    loo_cross = loo_defined & (omitted[0, :, None, :] > 0) & (omitted[1, None, :, :] < 0)
    loo_count = loo_cross.sum(axis=(0, 1))
    # A broader measure avoids selecting one maximum: positive means more firing after offset.
    total = phase_rates.sum(axis=-1)
    balance = np.divide(phase_rates[..., offsets > 0].sum(axis=-1)
                        - phase_rates[..., offsets < 0].sum(axis=-1), total,
                        out=np.full(total.shape, np.nan), where=total > 0)

    rows = []
    for first in range(3, n - 6):
        last = first + 5
        a, b = latencies[:, first - 1], latencies[:, last - 1]
        good = np.isfinite(a + b)
        early = good & (b - a <= -threshold + 1e-7)
        late = good & (b - a >= threshold - 1e-7)
        rows.append(dict(before_center=first, during_center=last, comparable=int(good.sum()),
                         earlier=int(early.sum()), later=int(late.sum()),
                         earlier_fraction=early.sum() / good.sum(), later_fraction=late.sum() / good.sum(),
                         net_fraction=(early.sum() - late.sum()) / good.sum(),
                         positive_to_negative=int((good & (a > 0) & (b < 0)).sum())))
    scan = pd.DataFrame(rows)
    selected_scan = scan.loc[scan.during_center.eq(center)].iloc[0]
    rank = int((scan.net_fraction > selected_scan.net_fraction + 1e-12).sum() + 1)
    output = root / f'{condition}_offset_transition_trial_{center}'
    output.mkdir(parents=True, exist_ok=True)
    table = units[['id', 'ccf_acronym', 'label', 'decoder_label', 'ccf_dv']].copy()
    for i, name in enumerate(['before', 'during', 'after']):
        table[f'{name}_peak_s'] = peaks[i]
        table[f'{name}_boundary'] = edge[i]
        table[f'{name}_post_minus_pre_balance'] = balance[i]
    table['shift_s'] = during - before
    table['comparable'] = valid
    table['positive_to_negative'] = cross
    table['earlier_at_least_threshold'] = earlier
    table['returned_positive'] = returned
    table['loo_crossing_combinations_of_25'] = loo_count
    table['loo_defined_combinations_of_25'] = loo_defined.sum(axis=(0, 1))
    table.sort_values(['positive_to_negative', 'loo_crossing_combinations_of_25', 'shift_s'],
                      ascending=[False, False, True]).to_csv(output / 'neuron_participation.csv', index=False)
    scan.to_csv(output / 'population_transition_scan.csv', index=False)
    with Recording(cfg.recording) as recording:
        audit = audit_trials(recording)[0]
    manifests = []
    for name, idx in zip(['before', 'during', 'after'], window_indices):
        frame = trials.iloc[idx].copy()
        frame.insert(0, 'phase', name)
        side = 'L' if condition.startswith('left') else 'R'
        frame['chosen_reward_probability'] = audit.loc[frame.trial_index, f'reward_probability{side}'].to_numpy()
        manifests.append(frame)
    manifest = pd.concat(manifests)
    manifest.to_csv(output / 'compared_trials.csv', index=False)
    report = [f'{condition}: offset peak transition; window centers {centers.tolist()}',
              f'Full windows: {[(int(t-2), int(t+2)) for t in centers]}',
              f'Comparable: {valid.sum()}/{len(units)}; undefined in either window: {(~valid).sum()}',
              f'Positive to negative: {cross.sum()}/{valid.sum()} ({cross.sum()/valid.sum():.1%})',
              f'Earlier by >= {threshold:g}s: {earlier.sum()}/{valid.sum()}; later: {later.sum()}/{valid.sum()}',
              f'Median paired shift: {np.median((during-before)[valid]):.3f}s',
              f'Rank of net directional fraction among all {len(scan)} full-window pairs: {rank}',
              f'Excluding either boundary peak: positive-to-negative {(cross & interior).sum()}/{interior.sum()}; '
              f'earlier {(earlier & interior).sum()}/{interior.sum()}; later {(later & interior).sum()}/{interior.sum()}',
              f'Crossers with either boundary peak: {(cross & ~interior).sum()}/{cross.sum()}',
              f'Crossers returning to positive in third window: {returned.sum()}/{(cross & np.isfinite(after)).sum()} evaluable',
              f'Crossers retained in >=20/25 leave-one-out combinations: {(cross & (loo_count >= 20)).sum()}/{cross.sum()}',
              f'Crossers retained in all25 combinations: {(cross & (loo_count == 25)).sum()}/{cross.sum()}',
              f'Crossers whose post-minus-pre firing balance also decreases: {(cross & (balance[1]<balance[0])).sum()}/{cross.sum()}',
              f'All comparable neurons whose post-minus-pre firing balance decreases: {(valid & (balance[1]<balance[0])).sum()}/{valid.sum()}']
    for name, frame in manifest.groupby('phase', sort=False):
        report.append(f'{name}: condition trials {frame.condition_trial.min()}-{frame.condition_trial.max()}; '
                      f'onsets {frame.onset_s.min()/60:.2f}-{frame.onset_s.max()/60:.2f} min; '
                      f'chosen reward probabilities {frame.chosen_reward_probability.to_list()}')
    methods = ('\nExploratory description of a visually selected event. Center 63 was selected after examining the '
               'neighborhood of trial 60; scan rank is descriptive, not a p-value. Windows contain disjoint '
               'sets of five same-condition trials, though separate positions in the scan overlap. '
               'Neurons are not assumed independent. No significance or anatomical enrichment claim is made.\n'
               'Peak extraction uses the original cached 100ms bins, Gaussian sigma100ms, search +/-0.5s. '
               'A multiple-bout trial is equally weighted after averaging its bouts. '
               'Defined peaks at search boundaries need not be local maxima. '
               'The 200ms threshold is two bins; positive-to-negative crossing has no minimum effect threshold. '
               'Leave-one-out counts enumerate all25 pairings of four-trial subsets, not independent tests or probabilities. '
               'Balance=(sum firing after offset - sum firing before offset)/sum firing across the search window. '
               'This examines redistribution of firing rather than only argmax position; it still uses the same data. '
               'Participant labels are descriptive candidates for subsequent PSTH inspection, not validated response classes.\n')
    (output / 'results_and_methods.txt').write_text('\n'.join(report) + '\n' + methods)
    print('\n'.join(report), flush=True)
    plot(output, condition, center, centers, latencies, units, scan, peaks, valid, cross, threshold)


def plot(output, condition, center, centers, latencies, units, scan, peaks, valid, cross, threshold):
    fig = plt.figure(figsize=(13, 9), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[.8, 1.6])
    ax = fig.add_subplot(grid[0, :])
    ax.plot(scan.during_center, 100*scan.earlier_fraction, color='#225ea8', label=f'Earlier by ≥{threshold:g} s')
    ax.plot(scan.during_center, 100*scan.later_fraction, color='#c43b3b', label=f'Later by ≥{threshold:g} s')
    ax.axvline(center, color='black', ls='--', lw=1)
    ax.set(xlabel='Later window center · trial within condition', ylabel='Comparable neurons (%)',
           title='Population shifts between nonoverlapping five-trial windows', ylim=(0, 65))
    ax.legend(frameon=False, ncol=2, loc='upper right')
    ax.spines[['top', 'right']].set_visible(False)
    ax = fig.add_subplot(grid[1, 0])
    order = np.argsort(units.ccf_dv, kind='stable')
    lo, hi = max(1, center-15), min(latencies.shape[1], center+15)
    cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#bdbdbd')
    image = ax.imshow(latencies[order, lo-1:hi], cmap=cmap, vmin=-.5, vmax=.5, aspect='auto',
                      interpolation='nearest', extent=(lo-.5, hi+.5, len(units)+.5, .5))
    for t in centers:
        ax.axvline(t, color='black', ls=':', lw=1)
    ax.set(xlabel='Trial within condition · five-trial window center', ylabel='Neuron rank · dorsal → ventral',
           title='The selected band in the original peak-timing map')
    fig.colorbar(image, ax=ax, location='bottom', label='Peak time relative to bout offset (s)', shrink=.85)
    ax = fig.add_subplot(grid[1, 1])
    # Bubble area shows neuron counts at each pair of discretized peak times.
    pairs, counts = np.unique(peaks[:2, valid].T.round(6), axis=0, return_counts=True)
    ax.axhspan(-.5, 0, xmin=.5, xmax=1, color='#e2eef8', zorder=0)
    scatter = ax.scatter(pairs[:, 0], pairs[:, 1], s=counts*19, c=counts, cmap='viridis', edgecolor='black', lw=.5)
    ax.plot([-.5, .5], [-.5, .5], color='gray', ls='--', lw=1)
    ax.axhline(0, color='gray', lw=.7); ax.axvline(0, color='gray', lw=.7)
    ax.set(xlim=(-.5,.5), ylim=(-.5,.5), aspect='equal',
           xlabel=f'Before: trials {centers[0]-2}–{centers[0]+2} · peak time (s)',
           ylabel=f'During: trials {centers[1]-2}–{centers[1]+2} · peak time (s)',
           title=f'{cross.sum()} / {valid.sum()} peaks cross from after to before offset')
    fig.colorbar(scatter, ax=ax, location='bottom', label='Neurons at each pair of peak times', shrink=.85)
    fig.suptitle(f'December 10 · {condition.replace("_", " · ").title()} · Bout-offset timing shift', fontsize=17)
    fig.savefig(output / 'population_offset_transition.png', dpi=180)
    plt.close(fig)
    print(output / 'population_offset_transition.png', flush=True)
