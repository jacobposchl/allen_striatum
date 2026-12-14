"""Audit saved bout alignments and shared five-trial population timing changes."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.bout_event_correlations import CONDITIONS, average_bouts
from src.experiments.tuning.bout_event_peak_timing import peak_timing


def run(cfg, source_timestamps):
    root = resolve(cfg.output)
    output = root / 'bout_boundary_audit'
    output.mkdir(exist_ok=True)
    events = pd.read_csv(root / 'included_bouts.csv')
    trials = pd.read_csv(root / 'trials.csv')
    units = pd.read_csv(resolve(cfg.source) / 'units.csv')
    with np.load(root / 'cache/peak_timing.npz') as cached:
        latency, rates = cached['latency_s'], cached['trial_rate_hz']
        offsets, boundaries = cached['offsets_s'], cached['boundary_peak']
    notes = []
    with Recording(cfg.recording) as recording, np.load(source_timestamps) as original:
        for side in ['left', 'right']:
            np.testing.assert_array_equal(recording.events(f'{side}_lick'), original[side])
        source_spikes, index, ids = original['spikes'], original['spike_index'], original['unit_ids']
        for row, unit_id in enumerate(recording.units.id):
            source_row = np.flatnonzero(ids == unit_id).item()
            first = 0 if source_row == 0 else index[source_row - 1]
            np.testing.assert_array_equal(recording.spikes(row), source_spikes[first:index[source_row]])
        notes.append(f'Original NWB versus canonical HDF5: all lick timestamps and all {len(ids)} units\' spike timestamps match exactly.')
        origin = recording.info['origin_s']
        contacts = np.sort(np.r_[recording.events('left_lick'), recording.events('right_lick')]) - origin
        starts = np.r_[0, np.flatnonzero(np.diff(contacts) > .5) + 1]
        ends = np.r_[starts[1:] - 1, len(contacts) - 1]
        # Nearest source onset, independent of saved offset and duration.
        selected = abs(contacts[starts, None] - events.onset_s.to_numpy()).argmin(axis=0)
        a, b = starts[selected], ends[selected]
        np.testing.assert_allclose(contacts[a], events.onset_s, rtol=0, atol=1e-8)
        np.testing.assert_allclose(contacts[b], events.offset_s, rtol=0, atol=1e-8)
        np.testing.assert_allclose(contacts[b] - contacts[a], events.duration_s, rtol=0, atol=1e-8)
        events['lick_contacts'] = b - a + 1
        events['preceding_gap_s'] = contacts[a] - contacts[np.maximum(a - 1, 0)]
        events['following_gap_s'] = contacts[np.minimum(b + 1, len(contacts) - 1)] - contacts[b]
        events.loc[a == 0, 'preceding_gap_s'] = np.nan
        events.loc[b == len(contacts)-1, 'following_gap_s'] = np.nan
        assert (events.preceding_gap_s.dropna() > .5).all()
        assert (events.following_gap_s.dropna() > .5).all()
        audited, _ = audit_trials(recording)
        for event in events.itertuples():
            trial = audited.loc[event.trial_index]
            assert trial.usable and trial.goCue_start_time <= event.onset_s < trial.stop_time
            assert event.condition == f'{"left" if trial.animal_response == 0 else "right"}_{"reward" if trial.rewarded else "omission"}'
        choice_error = audited.loc[trials.trial_index, 'choice_lick_time_error_s'].abs().max()
        notes.extend([f'All {len(events)} saved onsets, offsets, durations and trial assignments pass reconstruction from lick contacts.',
                      f'Maximum choice-to-lick timing error among included trials: {1000 * choice_error:.3f} ms.',
                      f'{sum(a == b)}/{len(events)} bouts are single contacts; {sum(trials.bouts > 1)}/{len(trials)} trials have multiple bouts.',
                      f'{sum(np.diff(contacts) < .02)}/{len(contacts)-1} consecutive contact intervals are below 20 ms; this alone does not establish sensor error.'])
        for gap in [.4, .6]:
            new_starts = np.r_[0, np.flatnonzero(np.diff(contacts) > gap) + 1]
            new_ends = np.r_[new_starts[1:] - 1, len(contacts) - 1]
            new_index = np.searchsorted(new_starts, a, side='right') - 1
            onset_delta = contacts[new_starts[new_index]] - events.onset_s
            offset_delta = contacts[new_ends[new_index]] - events.offset_s
            events[f'onset_change_gap_{gap:g}_s'] = onset_delta
            events[f'offset_change_gap_{gap:g}_s'] = offset_delta
            notes.append(f'Gap {gap:g} s: {sum(abs(onset_delta)>1e-8)} onsets and {sum(abs(offset_delta)>1e-8)} offsets change among the original {len(events)} anchors. Maximum absolute offset change {abs(offset_delta).max():.3f} s.')
        # Verify that cached snippets were in fact aligned to each actual event.
        dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
        margin = np.ceil(4 * sigma / dt) * dt
        lo, hi = cfg.response_start_s - margin, cfg.response_stop_s + margin
        edges = np.linspace(lo, hi, round((hi-lo)/dt)+1)
        centers = (edges[:-1] + edges[1:])/2
        search = (centers >= cfg.response_start_s) & (centers < cfg.response_stop_s)
        event_edges = np.stack([contacts[a], contacts[b]], axis=1)[..., None] + edges
        event_trials = pd.Series(trials.index, index=trials.trial_index).loc[events.trial_index].to_numpy()
        for u, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row)) - origin
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=-1)
            smoothed = gaussian_filter1d(counts / dt, sigma / dt, axis=-1, mode='constant', truncate=4)
            rebuilt = average_bouts(smoothed[..., search], event_trials, trials.bouts.to_numpy())
            np.testing.assert_allclose(rebuilt, rates[:, u], atol=2e-5, rtol=2e-6)
        notes.append(f'All cached trial response profiles for {len(units)} units match recomputation using reconstructed event boundaries.')
    events.to_csv(output / 'bout_checks.csv', index=False)
    per_trial = events.groupby('trial_index').agg(duration_s=('duration_s', 'mean'),
        single_fraction=('lick_contacts', lambda x: np.mean(x == 1)),
        sensitive_fraction=('offset_change_gap_0.4_s', lambda x: np.mean(abs(x) > 1e-8)))
    sensitive = ((abs(events['offset_change_gap_0.4_s']) > 1e-8) |
                 (abs(events['offset_change_gap_0.6_s']) > 1e-8))
    per_trial['sensitive_fraction'] = sensitive.groupby(events.trial_index).mean()
    fig, axes = plt.subplots(4, 4, figsize=(18, 13), gridspec_kw={'height_ratios':[1,1,1,1.3]})
    summary, transitions = [], []
    before = int(cfg.rolling_trials)//2
    after = int(cfg.rolling_trials)-before-1
    for c, condition in enumerate(CONDITIONS):
        selected_trials = trials[trials.condition.eq(condition)].reset_index(drop=True)
        n = len(selected_trials)
        behavior = per_trial.reindex(selected_trials.trial_index).reset_index(drop=True)
        duration, spans, sensitive_window = [], [], []
        for j in range(n):
            first, last = max(0, j-before), min(n, j+after+1)
            local_ids = pd.Index(trials.trial_index).get_indexer(selected_trials.trial_index.iloc[first:last])
            actual_peak, _ = peak_timing(rates[local_ids].mean(axis=0, dtype=np.float64), offsets)
            np.testing.assert_allclose(actual_peak, latency[c, :, j], atol=1e-8, equal_nan=True)
            duration.append(behavior.duration_s.iloc[first:last].mean())
            spans.append((selected_trials.onset_s.iloc[last-1] - selected_trials.onset_s.iloc[first])/60)
            sensitive_window.append(behavior.sensitive_fraction.iloc[first:last].max() > 0)
        values = latency[c, :, :n, 1]
        change = np.diff(values, axis=1)
        valid = np.isfinite(change)
        fraction = ((abs(change) >= .2-1e-8) & valid).sum(axis=0) / valid.sum(axis=0)
        mean_change = np.nanmean(change, axis=0)
        duration = np.asarray(duration)
        correlation = np.corrcoef(mean_change, np.diff(duration))[0,1]
        largest = int(fraction.argmax())
        first, last = max(0, largest-before), min(n, largest+after+2)
        sensitive_pair = any(sensitive_window[largest:largest+2])
        summary.append(dict(condition=condition, duration_vs_mean_peak_change_r=correlation,
            median_window_span_min=np.median(spans), max_window_span_min=max(spans),
            largest_transition_from=largest+1, largest_transition_to=largest+2,
            largest_fraction_shifting_200ms=fraction[largest],
            largest_transition_threshold_sensitive=sensitive_pair))
        for j in range(n-1):
            transitions.append(dict(condition=condition, from_condition_trial=j+1, to_condition_trial=j+2,
                comparable_units=int(valid[:,j].sum()), fraction_shifting_200ms=fraction[j],
                mean_peak_change_s=mean_change[j], mean_duration_change_s=duration[j+1]-duration[j]))
        x = np.arange(1, n+1)
        axes[0,c].plot(x, duration, color='#7b3294')
        sensitive_x = x[np.asarray(sensitive_window)]
        axes[0,c].scatter(sensitive_x, duration[np.asarray(sensitive_window)], color='#e68613', s=10, zorder=3)
        axes[0,c].set_title(condition.replace('_', ' · ').title())
        axes[1,c].plot(x[1:], 100*fraction, color='#2166ac')
        axes[1,c].axvline(largest+2, color='#444', ls='--')
        axes[1,c].set_ylim(0,45)
        axes[2,c].plot(x, spans, color='#555')
        axes[2,c].set_xlabel('Trial within condition')
        for row in range(3):
            axes[row,c].set_xlim(1,n)
            axes[row,c].spines[['top','right']].set_visible(False)
        ax=axes[3,c]
        shown=selected_trials.iloc[first:last]
        for row, trial in enumerate(shown.itertuples()):
            bouts=events[events.trial_index.eq(trial.trial_index)]
            anchor=bouts.onset_s.min()
            local_contacts=contacts[(contacts>=anchor-.6)&(contacts<=anchor+4)]-anchor
            ax.vlines(local_contacts,row-.22,row+.22,color='#444',lw=1)
            ax.scatter(bouts.onset_s-anchor,np.full(len(bouts),row),color='#008837',s=32,zorder=3)
            ax.scatter(bouts.offset_s-anchor,np.full(len(bouts),row),color='#7b3294',s=32,marker='x',zorder=4)
        ax.set(yticks=np.arange(len(shown)), yticklabels=shown.condition_trial,
               ylim=(len(shown)-.5,-.5),xlim=(-.6,4), xlabel='Seconds from first bout onset',
               title=f'Largest transition: {largest+1} → {largest+2}')
        ax.spines[['top','right']].set_visible(False)
    for row, label in enumerate(['Mean bout duration (s)','Units shifting ≥200 ms (%)','Window span (minutes)','Condition trial · raw licks']):
        axes[row,0].set_ylabel(label)
    fig.suptitle('December 10 · Bout-boundary and shared-shift audit', fontsize=19)
    fig.text(.5,.935,'Five-trial windows · orange: gap-sensitive bout present · green: onset · purple: last lick (offset)',ha='center')
    fig.tight_layout(rect=[0,.01,1,.92],h_pad=2,w_pad=2)
    fig.savefig(output/'bout_boundary_diagnostics.png',dpi=180)
    plt.close(fig)
    summary=pd.DataFrame(summary)
    summary.to_csv(output/'condition_summary.csv',index=False)
    pd.DataFrame(transitions).to_csv(output/'population_transitions.csv',index=False)
    notes.append('All five-trial peak estimates match independently rebuilt trial-window averages.')
    notes.append('Offset maximum occurs at a search-window edge for '
                 f'{boundaries[...,1].sum()/np.isfinite(latency[...,1]).sum():.1%} of defined estimates; edge maxima need not be local peaks.')
    notes.extend(['\nCondition summaries:\n'+summary.to_string(index=False),
        '\nInterpretation: No timestamp-copying, clock-subtraction, bout-indexing, trial-labeling or cached-alignment error was detected. '
        'Offset is the last recorded contact before a >0.5 s gap, not an independently measured movement stop. '
        'Source timestamp agreement cannot validate sensor performance or physical movement timing. '
        'Threshold-sensitive offsets are uncommon overall; single contacts and multi-bout trials remain interpretation issues. '
        'Population-average shift versus duration-change correlations are descriptive only and do not support a universal duration explanation. '
        'Different neurons can still follow onset or offset individually. '
        'Five same-condition trials can span substantial recording time. Moving the window replaces one trial, '
        'which can move maxima in many units together; this alone does not identify their biological cause. '
        'Sparse firing and edge maxima also limit peak reliability. No claim of neural drift or sensor failure follows from these plots.'])
    (output/'audit_report.txt').write_text('\n'.join(notes)+'\n')
    print('\n'.join(notes),flush=True)
    print(output/'bout_boundary_diagnostics.png',flush=True)
