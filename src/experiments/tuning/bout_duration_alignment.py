"""Duration-stratified responses using identical bouts for both alignments."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording

FAMILIES = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
GROUPS = ['Short', 'Medium', 'Long']
COLORS = ['#2878b5', '#d18a16', '#b23a75']
EVENT_COLORS = ['#16853d', '#722a9b']


def plot_duration_distributions(cfg):
    """Count each included bout once, using the preceding analysis's exact cutoffs."""
    output = resolve(cfg.output)
    events = pd.read_csv(output / 'bout_duration_selection.csv')
    groups = pd.read_csv(output / 'duration_groups.csv')
    included = events.loc[events.included].copy()
    assert included.event_index.is_unique
    # CSV round trips can put single-lick durations a few picoseconds below zero.
    single_lick = included.lick_count.eq(1)
    np.testing.assert_allclose(included.loc[single_lick, 'duration_s'], 0, atol=1e-8)
    included.loc[single_lick, 'duration_s'] = 0.
    assert np.isfinite(included.duration_s).all() and included.duration_s.ge(0).all()
    bin_width = .1
    maximum = np.ceil(included.duration_s.max() / bin_width) * bin_width
    bins = np.arange(0, maximum + bin_width / 2, bin_width)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for family, ax in zip(FAMILIES, axes.ravel()):
        part = included.loc[included.condition.eq(family)]
        saved = groups.loc[groups.condition.eq(family)].set_index('duration_group')
        cutoffs = saved.iloc[0][['lower_cutoff_s', 'upper_cutoff_s']].to_numpy(dtype=float)
        np.testing.assert_array_equal(np.searchsorted(cutoffs, part.duration_s, side='left'),
                                      part.duration_group)
        samples = [part.loc[part.duration_group.eq(g), 'duration_s'].to_numpy() for g in range(3)]
        np.testing.assert_array_equal([len(x) for x in samples], saved.loc[GROUPS, 'bouts'])
        counts, _, _ = ax.hist(samples, bins=bins, stacked=True, color=COLORS,
                               edgecolor='white', linewidth=.45,
                               label=[f'{name} (n={len(x)})' for name, x in zip(GROUPS, samples)])
        assert np.isclose(counts[-1].sum(), len(part))
        ax.set_ylim(0, counts[-1].max() * 1.28)
        for cutoff in cutoffs:
            ax.axvline(cutoff, color='#333333', ls='--', lw=1.3)
            ax.text(cutoff + .025, .96, f'{cutoff:.3f} s', rotation=90,
                    va='top', ha='left', transform=ax.get_xaxis_transform(), fontsize=9,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=1))
        ax.set_title(f'{family.replace("_", " · ").title()} · {len(part)} bouts / '
                     f'{part.trial_index.nunique()} trials', fontsize=14)
        ax.set_ylabel('Number of bouts')
        ax.set_xlim(0, maximum)
        ax.legend(frameon=False, fontsize=9, loc='upper right')
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel('Licking-bout duration (s)')
    fig.suptitle('December 10 · Licking-bout duration distributions', fontsize=22, y=.98)
    fig.text(.5, .925, 'Dashed lines: within-family 33rd and 67th percentiles · 100-ms histogram bins',
             ha='center', fontsize=12)
    fig.text(.5, .025, 'Each bout counted once using the exact preceding selection. '
             'Duration = last lick − first lick; single-lick bouts have duration 0.\n'
             'Short / medium / long are quantile groups, not inferred clusters.', ha='center', fontsize=10)
    fig.subplots_adjust(left=.075, right=.98, top=.85, bottom=.14, hspace=.32, wspace=.20)
    path = output / 'bout_duration_distributions.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)
    print(included.groupby('condition').agg(bouts=('event_index', 'size'),
          trials=('trial_index', 'nunique'), single_lick_bouts=('lick_count', lambda x: int(x.eq(1).sum()))).to_string())


def trial_averages(values, trial_ids):
    """Average bouts within trial before giving every represented trial equal weight."""
    _, inverse = np.unique(trial_ids, return_inverse=True)
    counts = np.bincount(inverse)
    result = np.zeros((len(counts), values.shape[1]))
    np.add.at(result, inverse, values)
    return result / counts[:, None]


def run(cfg):
    response_cfg = OmegaConf.load(resolve(cfg.response_config))
    source, output = resolve(response_cfg.source), resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(source / 'units.csv')
    pairs = pd.read_csv(source / 'psth_selected_unit_bouts.csv')
    events = pd.read_csv(source / 'psth_bout_events.csv')
    gap = float(OmegaConf.load(source / 'config.yaml').bout_gap_s)
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    margin = int(np.ceil(4 * sigma / dt))
    windows = [tuple(cfg.onset_window_s), tuple(cfg.offset_window_s)]
    edges, times = [], []
    for start, stop in windows:
        count = round((stop - start) / dt)
        assert np.isclose(count * dt, stop - start)
        padded = start + np.arange(-margin, count + margin + 1) * dt
        edges.append(padded)
        times.append((padded[:-1] + padded[1:])[margin:-margin] / 2)
    baseline_window = [float(response_cfg.baseline_start_s), float(response_cfg.baseline_stop_s)]
    support_rows, curve_rows, examples_rows, summary_rows = [], [], [], []
    with Recording(response_cfg.recording) as recording:
        current = recording.units.set_index('id').loc[units.id]
        np.testing.assert_allclose(units.drift_ptp, current.drift_ptp, equal_nan=True)
        keep = np.flatnonzero(np.isfinite(current.drift_ptp.to_numpy()))
        assert set(units.iloc[keep].ccf_acronym) <= {'CP', 'ACB'}
        assert set(units.iloc[keep].decoder_label.str.lower()) <= {'sua', 'mua'}
        pairs = pairs.loc[pairs.unit_index.isin(keep)].copy()
        np.testing.assert_array_equal(units.iloc[pairs.unit_index].id, pairs.unit_id)
        assert not pairs.duplicated(['unit_id', 'event_index']).any()
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        contacts = np.sort(np.r_[recording.events('left_lick'), recording.events('right_lick')]) - origin
        starts = np.flatnonzero(np.r_[True, np.diff(contacts) > gap])
        ends = np.r_[starts[1:] - 1, len(contacts) - 1]
        onsets = contacts[starts]
        index = np.clip(np.searchsorted(onsets, events.onset_s), 0, len(onsets) - 1)
        previous = np.maximum(index - 1, 0)
        index = np.where(abs(onsets[previous] - events.onset_s.to_numpy()) <
                         abs(onsets[index] - events.onset_s.to_numpy()), previous, index)
        np.testing.assert_allclose(onsets[index], events.onset_s, atol=1e-8, rtol=0)
        events['offset_s'] = contacts[ends[index]]
        events['duration_s'] = contacts[ends[index]] - onsets[index]
        events['lick_count'] = ends[index] - starts[index] + 1
        lower = np.minimum(events.onset_s + min(edges[0][0], baseline_window[0], -gap),
                           events.offset_s + edges[1][0])
        upper = np.maximum(events.onset_s + edges[0][-1],
                           events.offset_s + max(edges[1][-1], gap))
        events['complete_windows'] = np.logical_or.reduce([(lower >= a) & (upper <= b) for a, b in bounds])
        events['used_by_retained_unit'] = events.event_index.isin(pairs.event_index)
        events['included'] = events.complete_windows & events.used_by_retained_unit
        events['duration_group'] = -1
        for family in FAMILIES:
            mask = events.included & events.condition.eq(family)
            thresholds = events.loc[mask, 'duration_s'].quantile([1/3, 2/3]).to_numpy()
            if not thresholds[0] < thresholds[1]:
                raise ValueError(f'{family}: tied duration cutoffs do not define three groups')
            events.loc[mask, 'duration_group'] = np.searchsorted(thresholds, events.loc[mask, 'duration_s'], side='left')
            for group in range(3):
                subset = events.loc[mask & events.duration_group.eq(group)]
                summary_rows.append(dict(condition=family, duration_group=GROUPS[group],
                                         bouts=len(subset), trials=subset.trial_index.nunique(),
                                         minimum_duration_s=subset.duration_s.min(),
                                         maximum_duration_s=subset.duration_s.max(),
                                         median_duration_s=subset.duration_s.median(),
                                         lower_cutoff_s=thresholds[0], upper_cutoff_s=thresholds[1]))
        events.to_csv(output / 'bout_duration_selection.csv', index=False)
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(output / 'duration_groups.csv', index=False)
        print(summary[['condition', 'duration_group', 'bouts', 'trials', 'median_duration_s']].to_string(index=False), flush=True)
        print(f'Excluded {int((events.used_by_retained_unit & ~events.complete_windows).sum())} bouts with incomplete aligned windows.', flush=True)
        pairs = pairs.loc[pairs.event_index.isin(events.loc[events.included, 'event_index'])]
        lookup = events.set_index('event_index')
        spikes_by_unit = {int(u): recording.spikes(int(units.iloc[u].source_unit_row)) - origin for u in keep}
        for family in FAMILIES:
            records = {}
            for unit_index, selected in pairs.loc[pairs.condition.eq(family)].groupby('unit_index'):
                bout = lookup.loc[selected.event_index].sort_values(['duration_s', 'event_index']).copy()
                np.testing.assert_array_equal(bout.condition, np.full(len(bout), family))
                spikes = spikes_by_unit[int(unit_index)]
                baseline = np.diff(np.searchsorted(spikes, bout.onset_s.to_numpy()[:, None] + baseline_window,
                                                  side='left'), axis=1).ravel() / np.diff(baseline_window)[0]
                rates, means, errors = [], [], []
                counts = [bout.loc[bout.duration_group.eq(g), 'trial_index'].nunique() for g in range(3)]
                for alignment, anchor in enumerate(['onset_s', 'offset_s']):
                    counts_bin = np.diff(np.searchsorted(spikes, bout[anchor].to_numpy()[:, None] + edges[alignment],
                                                        side='left'), axis=1)
                    rate = gaussian_filter1d(counts_bin.astype(float) / dt, sigma / dt, axis=1,
                                             truncate=4)[..., margin:-margin]
                    rates.append(rate)
                    group_means, group_errors = [], []
                    for group in range(3):
                        mask = bout.duration_group.eq(group).to_numpy()
                        trials = trial_averages(rate[mask] - baseline[mask, None], bout.trial_index.to_numpy()[mask])
                        supported = len(trials) >= int(cfg.minimum_trials_per_group)
                        mean = trials.mean(axis=0) if supported else np.full(rate.shape[1], np.nan)
                        error = trials.std(axis=0, ddof=1) / np.sqrt(len(trials)) if supported else np.full(rate.shape[1], np.nan)
                        group_means.append(mean)
                        group_errors.append(error)
                        if supported:
                            curve_rows.extend(dict(condition=family, unit_id=int(units.iloc[unit_index].id),
                                                   alignment=anchor.removesuffix('_s'), duration_group=GROUPS[group],
                                                   time_s=t, mean_delta_hz=m, sem_delta_hz=e)
                                              for t, m, e in zip(times[alignment], mean, error))
                    means.append(np.array(group_means))
                    errors.append(np.array(group_errors))
                unit = units.iloc[unit_index]
                records[int(unit.id)] = dict(unit=unit, bouts=bout, rates=rates, means=means, errors=errors, counts=counts)
                for group in range(3):
                    support_rows.append(dict(condition=family, unit_id=int(unit.id), duration_group=GROUPS[group],
                                             bouts=int(bout.duration_group.eq(group).sum()), trials=counts[group]))
            maps = resolve(cfg.maps_output) / 'by_condition' / family
            order = pd.read_csv(maps / 'normalized_hierarchical_row_order.csv').unit_id.to_numpy()
            if set(order) != set(records):
                raise ValueError('A neuron lost all aligned bouts; review selection before plotting')
            folder = output / family
            folder.mkdir(exist_ok=True)
            plot_population(records, order, times, family, summary, folder)
            coordinates = pd.read_csv(maps / 'normalized_pca_coordinates.csv').set_index('unit_id')
            eligible = [uid for uid in order if min(records[uid]['counts']) >= cfg.minimum_trials_per_group]
            eligible = coordinates.loc[eligible].sort_values('pc1').index.to_numpy()
            if len(eligible) < len(cfg.example_pc1_quantiles):
                raise ValueError('Insufficient supported neurons for the illustrative examples')
            examples = [int(eligible[round(float(q) * (len(eligible) - 1))]) for q in cfg.example_pc1_quantiles]
            assert len(set(examples)) == len(examples)
            plot_examples(records, examples, times, family, folder)
            for q, uid in zip(cfg.example_pc1_quantiles, examples):
                examples_rows.append(dict(condition=family, unit_id=uid, pc1_rank_quantile=q,
                                          pc1_score=coordinates.loc[uid, 'pc1']))
            print(f'{family}: {len(order)} neurons; examples {examples}', flush=True)
    pd.DataFrame(support_rows).to_csv(output / 'unit_group_support.csv', index=False)
    pd.DataFrame(curve_rows).to_csv(output / 'duration_group_response_curves.csv', index=False)
    pd.DataFrame(examples_rows).to_csv(output / 'example_neurons.csv', index=False)


def plot_population(records, order, times, family, summary, folder):
    # One shared scale per neuron across all duration groups and both alignments.
    scales = {uid: max(np.sqrt(np.nanmean(np.concatenate(records[uid]['means'], axis=1) ** 2)), 1e-9)
              for uid in order}
    matrices = [[np.array([records[uid]['means'][a][g] / scales[uid] for uid in order])
                 for g in range(3)] for a in range(2)]
    limit = np.nanquantile(np.abs(np.concatenate([x.ravel() for row in matrices for x in row])), .99)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#dddddd')
    for alignment in range(2):
        for group, ax in enumerate(axes[alignment]):
            image = ax.imshow(matrices[alignment][group], aspect='auto', interpolation='nearest',
                              cmap=cmap, vmin=-limit, vmax=limit,
                              extent=[times[alignment][0]-.01, times[alignment][-1]+.01, len(order)+.5, .5])
            ax.axvline(0, color=EVENT_COLORS[alignment], lw=1.3)
            row = summary.loc[summary.condition.eq(family) & summary.duration_group.eq(GROUPS[group])].iloc[0]
            other = row.median_duration_s * (1 if alignment == 0 else -1)
            if times[alignment][0] <= other <= times[alignment][-1]:
                ax.axvline(other, color=EVENT_COLORS[1-alignment], lw=1.2, ls='--')
            ax.set_xlabel(f'Time from bout {["onset", "offset"][alignment]} (s)')
            ax.set_title(f'{GROUPS[group]} · {row.minimum_duration_s:.2f}–{row.maximum_duration_s:.2f} s', fontsize=12)
            if group == 0:
                ax.set_ylabel('Neurons (same order in all panels)')
    fig.suptitle('December 10 · ' + family.replace('_', ' · ').title() + ' · Duration groups', fontsize=21, y=.98)
    fig.text(.5, .925, f'{len(order)} neurons · Baseline-subtracted responses · Shared scale within neuron', ha='center')
    fig.subplots_adjust(left=.07, right=.90, top=.86, bottom=.14, hspace=.31, wspace=.22)
    fig.colorbar(image, cax=fig.add_axes([.92,.25,.015,.5]), label='Δ firing rate / shared neuron RMS', extend='both')
    fig.text(.5, .035, 'Green: onset · purple: offset; dashed: median opposite boundary. Gray: fewer than 5 trials.\n'
             '20-ms bins; Gaussian smoothing σ = 50 ms. One RMS scale per neuron across both alignments and all groups.',
             ha='center', fontsize=10)
    fig.savefig(folder / 'population_duration_alignment.png', dpi=180)
    plt.close(fig)


def plot_examples(records, examples, times, family, folder):
    fig, axes = plt.subplots(len(examples), 4, figsize=(19, 11))
    for row, uid in enumerate(examples):
        record = records[uid]
        bout = record['bouts']
        duration = bout.duration_s.to_numpy()
        vmax = max(np.quantile(np.concatenate([x.ravel() for x in record['rates']]), .99), 1.)
        unit = record['unit']
        axes[row, 0].text(0, 1.21, f'Unit {uid} · {unit.ccf_acronym} · {unit.label}',
                          transform=axes[row, 0].transAxes, fontsize=12)
        for alignment in range(2):
            ax = axes[row, alignment]
            image = ax.imshow(record['rates'][alignment], cmap='magma', vmin=0, vmax=vmax,
                              interpolation='nearest', aspect='auto',
                              extent=[times[alignment][0]-.01, times[alignment][-1]+.01, len(bout)+.5, .5])
            ax.axvline(0, color=EVENT_COLORS[alignment], lw=1.3)
            boundary = duration * (1 if alignment == 0 else -1)
            inside = (boundary >= times[alignment][0]) & (boundary <= times[alignment][-1])
            ax.plot(np.where(inside, boundary, np.nan), np.arange(1, len(bout)+1),
                    color=EVENT_COLORS[1-alignment], lw=1.3)
            labels = bout.duration_group.to_numpy()
            for split in np.flatnonzero(np.diff(labels)) + 1:
                ax.axhline(split+.5, color='white', lw=.8, ls='--')
            ax.set_ylabel('Bouts (short → long)' if alignment == 0 else '')
            ax.set_xlabel(f'Time from bout {["onset", "offset"][alignment]} (s)')
            ax.set_title(f'{["Onset", "Offset"][alignment]} aligned · {len(bout)} bouts', fontsize=11)
            if alignment == 1:
                fig.colorbar(image, ax=ax, fraction=.035, pad=.015, label='Hz', extend='max')
            ax = axes[row, alignment + 2]
            for group, color in enumerate(COLORS):
                mean, sem = record['means'][alignment][group], record['errors'][alignment][group]
                ax.plot(times[alignment], mean, color=color, lw=1.6,
                        label=f'{GROUPS[group]} (n={record["counts"][group]})')
                ax.fill_between(times[alignment], mean-sem, mean+sem, color=color, alpha=.15, linewidth=0)
            ax.axvline(0, color=EVENT_COLORS[alignment], lw=1.3)
            ax.axhline(0, color='.5', lw=.6)
            ax.set(xlim=(times[alignment][0]-.01, times[alignment][-1]+.01), ylabel='Δ firing rate (Hz)',
                   xlabel=f'Time from bout {["onset", "offset"][alignment]} (s)',
                   title=f'{["Onset", "Offset"][alignment]} aligned · mean ± SEM')
            ax.legend(fontsize=7, loc='best', framealpha=.85)
        low = min(ax.get_ylim()[0] for ax in axes[row, 2:])
        high = max(ax.get_ylim()[1] for ax in axes[row, 2:])
        for ax in axes[row, 2:]:
            ax.set_ylim(low, high)
    fig.suptitle('December 10 · ' + family.replace('_', ' · ').title() + ' · Bout-duration comparison', fontsize=22, y=.985)
    fig.legend(handles=[Line2D([], [], color=c, label=l, lw=2) for c,l in zip(EVENT_COLORS,['Bout onset','Bout offset'])],
               loc='upper center', bbox_to_anchor=(.5,.955), ncol=2, frameon=False)
    fig.subplots_adjust(left=.055, right=.98, top=.86, bottom=.10, wspace=.39, hspace=.65)
    fig.text(.5, .025, 'Same bouts in both alignments; heatmap color scale shared within neuron (99th percentile ceiling). '
             '20-ms bins; Gaussian σ = 50 ms.\nBaseline: −2 to −0.5 s before onset for both views. '
             'Curves weight trials equally within each duration group; n = trials. Examples: PC1 rank 20%, 50%, 80%.',
             ha='center', fontsize=10)
    fig.savefig(folder / 'example_duration_alignment.png', dpi=180)
    plt.close(fig)
