"""Inspect saved bout endings against unsmoothed, recorded lick contacts."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.recording import Recording


def run(recording_id, source, minute_range=(30., 40.)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    source = Path(source)
    output = source / 'bout_boundary_audit/raw_contact_validation'
    output.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(source / 'included_bouts.csv')
    with Recording(recording_id) as recording:
        origin = float(recording.info['origin_s'])
        contacts_by_side = {side: recording.events(f'{side}_lick') - origin
                            for side in ['left', 'right']}
        bounds = recording.intervals('behavior') - origin
    contacts = np.sort(np.concatenate(list(contacts_by_side.values())))
    starts = np.r_[0, np.flatnonzero(np.diff(contacts) > .5) + 1]
    ends = np.r_[starts[1:] - 1, len(contacts) - 1]
    selected = abs(contacts[starts, None] - events.onset_s.to_numpy()).argmin(axis=0)
    first, last = starts[selected], ends[selected]
    np.testing.assert_allclose(contacts[first], events.onset_s, rtol=0, atol=1e-8)
    np.testing.assert_allclose(contacts[last], events.offset_s, rtol=0, atol=1e-8)
    np.testing.assert_allclose(events.offset_s - events.onset_s, events.duration_s, atol=1e-8)
    events['lick_contacts'] = last - first + 1
    next_contact = np.full(len(events), np.nan)
    has_next = last + 1 < len(contacts)
    next_contact[has_next] = contacts[last[has_next] + 1]
    events['next_contact_gap_s'] = next_contact - events.offset_s
    assert (events.next_contact_gap_s.dropna() > .5).all()
    confirmed = np.zeros(len(events), dtype=bool)
    for lower, upper in bounds:
        confirmed |= (events.offset_s >= lower) & (events.offset_s + .5 <= upper)
    assert confirmed.all()
    for gap in [.4, .6]:
        alternate_starts = np.r_[0, np.flatnonzero(np.diff(contacts) > gap) + 1]
        alternate_ends = np.r_[alternate_starts[1:] - 1, len(contacts) - 1]
        # Compare the segment containing the original onset, including splits/merges.
        indices = np.searchsorted(alternate_starts, first, side='right') - 1
        events[f'offset_change_gap_{gap:g}_s'] = contacts[alternate_ends[indices]] - events.offset_s
    events['threshold_sensitive'] = ((events['offset_change_gap_0.4_s'].abs() > 1e-8)
                                     | (events['offset_change_gap_0.6_s'].abs() > 1e-8))
    events.to_csv(output / 'validated_bout_offsets.csv', index=False)

    start, stop = minute_range
    shown = events[events.onset_s.between(start * 60, stop * 60, inclusive='left')]
    side_colors = {'left': '#2166ac', 'right': '#dc7626'}
    offset_color, onset_color = '#7b3294', '#008837'
    legend = [Line2D([], [], color=color, marker='|', linestyle='none', markersize=12,
                     label=f'{side.title()} spout contact') for side, color in side_colors.items()]
    legend += [Line2D([], [], color=offset_color, lw=2, label='Saved bout offset'),
               Line2D([], [], color=onset_color, marker='o', linestyle='none', label='Bout onset'),
               Line2D([], [], color='#555555', marker='*', linestyle='none', markersize=10,
                      label='Offset changes at 0.4 or 0.6 s threshold')]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True)
    for ax, condition in zip(axes.flat, ['left_reward', 'right_reward', 'left_omission', 'right_omission']):
        group = shown[shown.condition.eq(condition)].sort_values('onset_s')
        ax.axvspan(0, .5, color='#f0e7f5', zorder=0)
        ax.axvline(.5, color='#aaa', linestyle=':', lw=1)
        for row, bout in enumerate(group.itertuples()):
            for side, values in contacts_by_side.items():
                relative = values - bout.offset_s
                visible = relative[(relative >= -2.5) & (relative <= 1.5)]
                ax.vlines(visible, row - .32, row + .32, color=side_colors[side], lw=1.1)
            onset = bout.onset_s - bout.offset_s
            if onset >= -2.5:
                ax.plot(onset, row, 'o', color=onset_color, ms=3.5)
            if bout.threshold_sensitive:
                ax.plot(1.4, row, '*', color='#555555', ms=8)
        ax.axvline(0, color=offset_color, lw=1.8, alpha=.8)
        ax.set(xlim=(-2.5, 1.5), ylim=(len(group)-.5, -.5),
               title=f'{condition.replace("_", " · ").title()} · {len(group)} bouts')
        ticks = np.unique(np.linspace(0, len(group)-1, min(5, len(group)), dtype=int))
        ax.set_yticks(ticks, [f'{group.iloc[i].onset_s / 60:.2f}' for i in ticks])
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'December 10 · Raw lick contacts around saved bout offsets', fontsize=22, y=.98)
    fig.text(.5, .938, f'All {len(shown)} included bouts starting in minutes {start:g}–{stop:g} · One bout per row · No smoothing or trial averaging',
             ha='center', fontsize=12)
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .916), ncol=3, frameon=False)
    fig.supxlabel('Time from saved bout offset (s)', y=.055)
    fig.supylabel('Recording minute at bout onset · first → last', x=.02)
    fig.text(.5, .018, 'Shaded interval: the required 0.5 s without another recorded lick. This empty interval follows from the detection rule.',
             ha='center', fontsize=11)
    fig.subplots_adjust(left=.085, right=.98, top=.82, bottom=.12, hspace=.24, wspace=.18)
    fig.savefig(output / f'raw_lick_offset_rasters_{start:g}-{stop:g}min.png', dpi=180, facecolor='white')
    plt.close(fig)

    examples = []
    for outcome in ['reward', 'omission']:
        group = shown[shown.condition.str.endswith('_' + outcome) & ~shown.threshold_sensitive & (shown.lick_contacts > 1)]
        chosen = (group.duration_s - group.duration_s.median()).abs().idxmin()
        examples.append((f'{outcome.title()}: median-duration stable example', chosen))
    sensitive_zoom = shown[shown.threshold_sensitive]
    if len(sensitive_zoom):
        examples.append(('Threshold-sensitive example in 30–40 min', sensitive_zoom.index[0]))
    examples.append(('Largest extension with a 0.6 s threshold', events['offset_change_gap_0.6_s'].idxmax()))
    single = shown[shown.lick_contacts.eq(1)]
    if len(single) == 0:
        single = events[events.lick_contacts.eq(1)]
    examples.append(('Single-contact bout: onset equals offset', single.index[0]))
    examples.append(('Largest shortening with a 0.4 s threshold', events['offset_change_gap_0.4_s'].idxmin()))
    fig, axes = plt.subplots(3, 2, figsize=(17, 11), sharex=True)
    threshold_colors = {.4: '#cf9030', .5: offset_color, .6: '#148c8c'}
    for ax, (description, index) in zip(axes.flat, examples):
        bout = events.loc[index]
        ax.axvspan(max(-2.5, -bout.duration_s), 0, color='#eeeeee', zorder=0)
        ax.axvspan(0, .5, color='#f0e7f5', zorder=0)
        for row, (side, values) in enumerate(contacts_by_side.items()):
            relative = values - bout.offset_s
            visible = relative[(relative >= -2.5) & (relative <= 2.5)]
            ax.vlines(visible, row-.15, row+.15, color=side_colors[side], lw=1.5)
        for row, gap in enumerate([.4, .5, .6], start=2):
            shift = 0 if gap == .5 else bout[f'offset_change_gap_{gap:g}_s']
            ax.plot(shift, row, '|', color=threshold_colors[gap], ms=18, mew=3)
            ax.text(shift+.065, row, f'{shift:+.3f} s', va='center', fontsize=9, color=threshold_colors[gap])
        ax.axvline(0, color=offset_color, lw=1, alpha=.5)
        if bout.duration_s <= 2.5:
            ax.axvline(-bout.duration_s, color=onset_color, lw=1, linestyle='--')
        ax.set(xlim=(-2.5, 2.5), ylim=(4.65, -.5), yticks=range(5),
               yticklabels=['Left licks', 'Right licks', '0.4 s gap', '0.5 s gap', '0.6 s gap'])
        ax.set_title(f'{description}\n{bout.condition.replace("_", " · ").title()} · source trial {int(bout.trial_index)} · '
                     f'{bout.onset_s/60:.2f} min · {int(bout.lick_contacts)} contacts', fontsize=11, pad=10)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    fig.suptitle('How the gap threshold affects the detected bout offset', fontsize=22, y=.98)
    fig.text(.5, .935, 'Unsmoothed contact timestamps · Selected ordinary and edge cases · Threshold rows mark the alternative offset',
             ha='center', fontsize=12)
    fig.supxlabel('Time from the current 0.5 s-gap offset (s)', y=.045)
    fig.subplots_adjust(left=.085, right=.98, bottom=.11, top=.865, hspace=.55, wspace=.22)
    fig.savefig(output / 'raw_lick_offset_examples.png', dpi=180, facecolor='white')
    plt.close(fig)

    summary = (f'{len(events)}/{len(events)} saved offsets match reconstructed last-contact timestamps.\n'
               f'{len(shown)} bouts in minutes {start:g}–{stop:g}; {shown.threshold_sensitive.sum()} threshold-sensitive.\n'
               f'0.4 s gap changes {(events["offset_change_gap_0.4_s"].abs()>1e-8).sum()}/{len(events)} offsets; '
               f'0.6 s changes {(events["offset_change_gap_0.6_s"].abs()>1e-8).sum()}/{len(events)}.\n'
               f'{events.threshold_sensitive.sum()}/{len(events)} change under either alternative.\n'
               f'{events.lick_contacts.eq(1).sum()}/{len(events)} single-contact bouts.\n'
               'Raw inputs are event timestamps, not continuous sensor waveforms or video. '
               'Agreement validates implementation, not sensor sensitivity or the physical movement-stop time.\n')
    (output / 'validation_summary.txt').write_text(summary)
    print(summary)
    print(output)
