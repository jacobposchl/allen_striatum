"""Observed firing profiles and occupancy of the four saved functional groups."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.recording import Recording


CONDITIONS = ['ipsi_reward', 'contra_reward', 'ipsi_omission', 'contra_omission']
GROUP_COLORS = ['#417BAC', '#E09638', '#389477', '#A35C92']


def composition(units, output):
    units = units.copy()
    units['cell_type'] = units.label.replace({'Unlabeled': 'Untagged'})
    summaries, counts = [], []
    fields = ['ccf_acronym', 'cell_type', 'recording_id', 'animal', 'decoder_label', 'hemisphere']
    for group, frame in units.groupby('response_group'):
        row = dict(group=int(group), units=len(frame), population_percent=100*len(frame)/len(units),
                   recordings=frame.recording_id.nunique(), animals=frame.animal.nunique(),
                   median_behavior_rate_hz=frame.behavior_rate_hz.median())
        for field in fields:
            for value, number in frame[field].value_counts().items():
                population = int(units[field].eq(value).sum())
                counts.append(dict(group=int(group), annotation=field, category=str(value), units=int(number),
                                   percent_of_group=100*number/len(frame),
                                   category_total_units=population, percent_of_category=100*number/population))
        for label in ['D1', 'D2', 'Untagged']:
            row[label] = int(frame.cell_type.eq(label).sum())
        for region in ['CP', 'ACB']:
            row[region] = int(frame.ccf_acronym.eq(region).sum())
        for sorting in ['sua', 'mua']:
            row[sorting] = int(frame.decoder_label.eq(sorting).sum())
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'group_occupancy_summary.csv', index=False)
    pd.DataFrame(counts).to_csv(output/'annotation_occupancy.csv', index=False)
    recordings = pd.crosstab(units.recording_id, units.response_group)
    recordings.to_csv(output/'recording_counts.csv')
    assert np.array_equal(recordings.sum().to_numpy(), summary.units.to_numpy())
    return summary, units


def extract(cfg, output, units):
    source = Path(cfg.source)
    analysis = OmegaConf.load(source/'config.yaml')
    trials = pd.read_csv(Path(analysis.behavior_source)/'neural_trials.csv', float_precision='round_trip')
    primary = trials.loc[trials.window.eq('0_1s')].copy()
    other = trials.loc[trials.window.eq('1_2s')]
    if set(zip(primary.recording_id, primary.stored_trial_index)) != set(zip(other.recording_id, other.stored_trial_index)):
        raise ValueError('Response windows must use matched trials')
    scores = pd.read_csv(source/'neuron_response_scores.csv', float_precision='round_trip')
    scores = scores.loc[scores.window.eq('0_1s')]
    keys = ['recording_id', 'source_unit_row']
    units = units.merge(scores[keys+['response_sd_hz']], on=keys, validate='one_to_one')
    if not (units.response_sd_hz > 0).all():
        raise ValueError('All fixed-group units require a positive response scale')
    low, high = map(float, cfg.time_window_s)
    bins = int(round((high-low)/cfg.bin_size_s))
    edges = np.linspace(low, high, bins+1)
    centers = (edges[:-1]+edges[1:])/2
    zero, one = np.flatnonzero(np.isclose(edges, 0)).item(), np.flatnonzero(np.isclose(edges, 1)).item()
    edges[zero], edges[one] = 0, 1
    profiles = np.empty((len(units), 4, bins))
    surprise_profiles = np.empty((len(units), 2, 2, bins))
    support = []
    for recording_id, neurons in units.groupby('recording_id'):
        local = primary.loc[primary.recording_id.eq(recording_id)].copy()
        anchors, cues = local.outcome_time.to_numpy(), local.goCue_start_time.to_numpy()
        valid = (anchors+low >= local.start_time.to_numpy()) & (anchors+high <= local.stop_time.to_numpy())
        with Recording(Path(analysis.data_root)/(recording_id+'.h5')) as recording:
            origin = recording.info['origin_s']
            supported = np.zeros(len(local), bool)
            for left, right in recording.intervals('behavior', buffer_s=3)-origin:
                supported |= (anchors+low >= left)&(anchors+high <= right)
            if not (valid&supported).all():
                raise ValueError('PSTH window exceeds an audited trial or behavioral interval')
            np.testing.assert_array_equal(recording.units.iloc[neurons.source_unit_row].id.astype(str), neurons.id.astype(str))
            with np.load(source/'cache'/f'{recording_id}_0_1s.npz') as cache:
                np.testing.assert_array_equal(cache['stored_trial_index'], local.stored_trial_index)
                positions = pd.Index(cache['source_unit_row']).get_indexer(neurons.source_unit_row)
                if (positions < 0).any():
                    raise ValueError('Fixed-group unit absent from response cache')
                response_reference = cache['response_hz'][:, positions]
                baseline_reference = cache['baseline_hz'][:, positions]
            selections = {}
            for side in [0, 1]:
                for reward in [0, 1]:
                    mask = local.animal_response.eq(side).to_numpy() & local.rewarded.eq(reward).to_numpy()
                    magnitude = local.positive_rpe.to_numpy() if reward else local.negative_rpe_magnitude.to_numpy()
                    threshold = np.median(magnitude[mask])
                    selections[(side, reward)] = [mask & (magnitude <= threshold), mask & (magnitude > threshold)]
                    for level, chosen in zip(['low', 'high'], selections[(side, reward)]):
                        if chosen.sum() < cfg.minimum_surprise_trials:
                            raise ValueError('Insufficient within-choice/outcome surprise support')
                        support.append(dict(recording_id=recording_id, choice=side, reward=reward, surprise=level,
                                            trials=int(chosen.sum()), threshold=float(threshold),
                                            mean_error_magnitude=float(magnitude[chosen].mean())))
            for col, (index, neuron) in enumerate(neurons.iterrows()):
                spikes = recording.spikes(int(neuron.source_unit_row))-origin
                counts = np.diff(np.searchsorted(spikes, anchors[:, None]+edges[None, :]), axis=1)
                baseline = (np.searchsorted(spikes, cues)-np.searchsorted(spikes, cues-cfg.baseline_before_cue_s)) / cfg.baseline_before_cue_s
                np.testing.assert_allclose(counts[:, zero:one].sum(axis=1), response_reference[:, col], atol=1e-10)
                np.testing.assert_allclose(baseline, baseline_reference[:, col], atol=1e-10)
                changes = counts/cfg.bin_size_s-baseline[:, None]
                ipsi = 0 if neuron.hemisphere == 'Left' else 1
                for ci, (side, reward) in enumerate([(ipsi, 1), (1-ipsi, 1), (ipsi, 0), (1-ipsi, 0)]):
                    mask = local.animal_response.eq(side).to_numpy() & local.rewarded.eq(reward).to_numpy()
                    profiles[index, ci] = changes[mask].mean(axis=0)
                for oi, reward in enumerate([1, 0]):
                    for level in [0, 1]:
                        # Balance left/right choice instead of letting choice frequencies define surprise curves.
                        surprise_profiles[index, oi, level] = np.mean([
                            changes[selections[(side, reward)][level]].mean(axis=0) for side in [0, 1]], axis=0)
        print(f'{recording_id}: {len(neurons)} fixed-group units; {len(local)} matched trials', flush=True)
    pd.DataFrame(support).to_csv(output/'surprise_trial_support.csv', index=False)
    units.to_csv(output/'profile_units.csv', index=False)
    np.savez_compressed(output/'cache/neuron_profiles.npz', time_s=centers, baseline_change_hz=profiles,
                        surprise_baseline_change_hz=surprise_profiles)
    return units, centers, profiles, surprise_profiles


def plot_condition_profiles(cfg, output, units, time, profiles):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    groups = sorted(units.response_group.unique())
    colors = ['#287C61', '#287C61', '#9655A0', '#9655A0']
    if profiles.shape != (len(units), 4, len(time)) or not np.isfinite(profiles).all():
        raise ValueError('Expected finite, aligned neuron × condition × time profiles')
    # Smooth each neuron first so the band describes variation in the displayed curves.
    smoothed = gaussian_filter1d(profiles, cfg.smoothing_sigma_s/cfg.bin_size_s,
                                axis=-1, mode='nearest')
    fig, axes = plt.subplots(2, len(groups), figsize=(17, 8), sharex=True, sharey=True)
    rows = []
    for column, group in enumerate(groups):
        keep = units.response_group.eq(group).to_numpy()
        for row, side in enumerate(['Ipsi', 'Contra']):
            ax = axes[row, column]
            for ci in [row, row+2]:
                values = profiles[keep, ci]
                shown = smoothed[keep, ci].mean(axis=0)
                spread = smoothed[keep, ci].std(axis=0, ddof=1)
                ax.fill_between(time, shown-spread, shown+spread, color=colors[ci], alpha=.17,
                                linewidth=0)
                ax.plot(time, shown, color=colors[ci], lw=1.8)
                rows.extend(dict(group=int(group), condition=CONDITIONS[ci], metric='Hz', time_s=float(t),
                                 mean=float(v), median=float(med), std=float(sd),
                                 displayed_mean=float(m), displayed_std=float(s), units=int(keep.sum()))
                            for t, v, med, sd, m, s in zip(time, values.mean(axis=0),
                                np.median(values, axis=0), values.std(axis=0, ddof=1), shown, spread))
            ax.axvline(0, color='#222222', ls=':', lw=1)
            ax.axhline(0, color='#AAAAAA', lw=.8)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlim(time[0], time[-1])
            if row == 0:
                ax.set_title(f'G{group} · {keep.sum():,} units', color=GROUP_COLORS[column], fontsize=13)
            else:
                ax.set_xlabel('Time from outcome (s)')
            if column == 0:
                ax.set_ylabel(f'{side}\nChange from pre-cue baseline (Hz)')
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=color, label=label, lw=2)
               for color, label in [(colors[0], 'Reward'), (colors[2], 'Omission')]]
    handles.append(Patch(facecolor='#777777', alpha=.17, label='±1 SD across neurons'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .92), ncol=3, frameon=False, fontsize=11)
    fig.suptitle('Response groups: mean change from pre-cue baseline', fontsize=19, y=.98)
    fig.subplots_adjust(left=.07, right=.985, bottom=.09, top=.80, wspace=.18, hspace=.20)
    fig.savefig(output/'group_response_shapes.png', dpi=180, facecolor='white')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output/'group_condition_profiles.csv', index=False)


def plot_surprise_profiles(cfg, output, units, time, surprise):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    groups = sorted(units.response_group.unique())
    fig, axes = plt.subplots(2, len(groups), figsize=(17, 8), sharex=True, sharey='row')
    rows = []
    for col, group in enumerate(groups):
        keep = units.response_group.eq(group).to_numpy()
        values = surprise[keep]/units.loc[keep, 'response_sd_hz'].to_numpy()[:, None, None, None]
        mean = values.mean(axis=0)
        for oi, outcome in enumerate(['Reward', 'Omission']):
            ax = axes[oi, col]
            for level, color in enumerate(['#999999', '#C56D31']):
                ax.plot(time, gaussian_filter1d(mean[oi, level], cfg.smoothing_sigma_s/cfg.bin_size_s, mode='nearest'),
                        color=color, lw=1.8, label=['Low surprise', 'High surprise'][level])
                rows.extend(dict(group=int(group), outcome=outcome, surprise=['low', 'high'][level],
                                 time_s=float(t), mean_sd=float(v)) for t, v in zip(time, mean[oi, level]))
            ax.axvline(0, color='#222222', ls=':', lw=1)
            ax.axhline(0, color='#AAAAAA', lw=.8)
            ax.spines[['top', 'right']].set_visible(False)
            if col == 0:
                ax.set_ylabel(f'{outcome}: baseline change / response SD')
            if oi == 0:
                ax.set_title(f'G{group} · {keep.sum():,} units', color=GROUP_COLORS[col])
            else:
                ax.set_xlabel('Time from outcome (s)')
    fig.suptitle('Firing responses on low- and high-surprise trials', fontsize=19, y=.98)
    fig.legend(handles=[Line2D([], [], color=c, lw=2, label=l) for c, l in [('#999999', 'Low surprise'), ('#C56D31', 'High surprise')]],
               loc='upper center', bbox_to_anchor=(.5, .92), ncol=2, frameon=False)
    fig.text(.06, .03, 'High/low split at the median RPE magnitude separately within each recording × choice × outcome; both choice sides then receive equal weight.\n'
             'Reward surprise = 1 − chosen Q; omission surprise = chosen Q. Expectations come from the saved behavior-only Q-learning model.\n'
             'Observed responses retain other behavioral differences between surprise strata; these curves alone do not isolate an RPE effect. Grouping is descriptive.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.06, right=.985, bottom=.17, top=.80, wspace=.20, hspace=.25)
    fig.savefig(output/'group_surprise_response_shapes.png', dpi=180, facecolor='white')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output/'group_surprise_profiles.csv', index=False)


def plot_composition(units, summary, output):
    import matplotlib.pyplot as plt

    groups = summary.group.to_numpy()
    fig = plt.figure(figsize=(17, 13))
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.7], left=.07, right=.97, top=.90, bottom=.10,
                           hspace=.48, wspace=.30)
    ax = fig.add_subplot(grid[0, 0])
    ax.bar(groups, summary.units, color=GROUP_COLORS)
    for g, n, pct in zip(groups, summary.units, summary.population_percent):
        ax.text(g, n+20, f'{n:,}\n({pct:.1f}%)', ha='center', fontsize=10)
    ax.set(title='Occupancy of all grouped units', ylabel='Unit count', xticks=groups,
           xticklabels=[f'G{g}' for g in groups], ylim=(0, summary.units.max()*1.23))
    ax.spines[['top', 'right']].set_visible(False)
    specs = [(grid[0, 1], 'ccf_acronym', 'CP / ACB', ['CP', 'ACB'], ['#357EB0', '#D77D2B']),
             (grid[0, 2], 'cell_type', 'Cell type', ['D1', 'D2', 'Untagged'], ['#357EB0', '#D77D2B', '#C8CDD3']),
             (grid[1, 0], 'animal', 'Animal', sorted(units.animal.unique()), list(plt.get_cmap('tab10').colors[:4])),
             (grid[1, 1], 'decoder_label', 'Sorting label', ['sua', 'mua'], ['#568F7B', '#C8CDD3']),
             (grid[1, 2], 'hemisphere', 'Hemisphere', ['Left', 'Right'], ['#8275A8', '#69A5BA'])]
    for slot, field, title, categories, palette in specs:
        ax = fig.add_subplot(slot)
        table = pd.crosstab(units.response_group, units[field]).reindex(index=groups, columns=categories, fill_value=0)
        bottom = np.zeros(len(groups))
        for category, color in zip(categories, palette):
            numbers = table[category].to_numpy()
            fraction = numbers/summary.units.to_numpy()*100
            ax.barh(groups, fraction, left=bottom, color=color, label=str(category).upper() if field == 'decoder_label' else str(category))
            for group, start, percent, number in zip(groups, bottom, fraction, numbers):
                if percent >= 6:
                    ax.text(start+percent/2, group, str(number), ha='center', va='center', fontsize=9, color='#182430')
            bottom += fraction
        ax.set(title=title, xlim=(0, 100), yticks=groups, yticklabels=[f'G{g}' for g in groups], xlabel='% of each group')
        ax.invert_yaxis()
        ax.legend(frameon=False, ncol=min(4, len(categories)), loc='upper center', bbox_to_anchor=(.5, -.26), fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    ax = fig.add_subplot(grid[2, :])
    counts = pd.crosstab(units.recording_id, units.response_group).reindex(columns=groups, fill_value=0)
    fractions = counts.to_numpy()/summary.units.to_numpy()[None, :]*100
    im = ax.imshow(fractions.T, cmap='Blues', vmin=0, vmax=max(35, fractions.max()), aspect='auto')
    for i in range(len(groups)):
        for j in range(len(counts)):
            ax.text(j, i, f'{counts.iloc[j, i]}\n{fractions[j, i]:.1f}%', ha='center', va='center', fontsize=9,
                    color='white' if fractions[j, i] > fractions.max()*.6 else '#182430')
    labels = [f'{rid.split("_")[0]}\n{rid.split("_")[1]}' for rid in counts.index]
    ax.set(xticks=range(len(counts)), xticklabels=labels, yticks=range(len(groups)),
           yticklabels=[f'G{g}' for g in groups], title='Recording composition: count and % of each group')
    ax.tick_params(axis='x', labelsize=8)
    fig.colorbar(im, ax=ax, fraction=.02, pad=.02, label='% of group from recording')
    fig.suptitle('Which units occupy the four response-based groups?', fontsize=20, y=.97)
    fig.text(.5, .935, '2,447 units · 11 recordings · fixed response-based groups; no NuCLR grouping', ha='center', fontsize=12)
    fig.text(.07, .025, 'Segment labels are unit counts; percentages use each group as the denominator. Recording labels show animal and date; full IDs are in recording_counts.csv.\n'
             'Untagged means no D1/D2 label. SUA = single-unit; MUA = multiunit. The original selection contained 2,509 units; 62 lacked response variance in at least one window.\n'
             'These are descriptive response groups with low trial-split stability, not established cell types.', fontsize=9, color='#526171')
    fig.savefig(output/'group_neuron_occupancy.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg, plot_only=False, response_only=False):
    output, source = Path(cfg.output).resolve(), Path(cfg.source).resolve()
    if plot_only or response_only:
        units = pd.read_csv(output/'profile_units.csv', dtype={'animal': str})
        with np.load(output/'cache/neuron_profiles.npz') as saved:
            time, profiles, surprise = saved['time_s'], saved['baseline_change_hz'], saved['surprise_baseline_change_hz']
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output/'cache').mkdir()
        OmegaConf.save(cfg, output/'config.yaml', resolve=True)
        units = pd.read_csv(source/'functional_response_groups.csv', dtype={'animal': str})
        if units.duplicated(['recording_id', 'source_unit_row']).any() or set(units.response_group) != {1, 2, 3, 4}:
            raise ValueError('Expected the four fixed groups of unique units')
        units, time, profiles, surprise = extract(cfg, output, units)
    plot_condition_profiles(cfg, output, units, time, profiles)
    if response_only:
        print(f'Saved {output / "group_response_shapes.png"}', flush=True)
        return
    summary, units = composition(units, output)
    plot_surprise_profiles(cfg, output, units, time, surprise)
    plot_composition(units, summary, output)
    print(summary.to_string(index=False), flush=True)
    print(f'Saved {output}', flush=True)
