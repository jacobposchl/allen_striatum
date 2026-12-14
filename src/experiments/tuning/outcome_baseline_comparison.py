"""Trial-specific pre-cue baseline correction for outcome and RPE-sign scatters."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording


def run(source, baseline_seconds=2.0, window='0_1s', bootstrap_repeats=1000, block_trials=20):
    source = Path(source).resolve()
    cfg = OmegaConf.load(source/'config.yaml')
    if not np.isfinite(baseline_seconds) or baseline_seconds <= 0:
        raise ValueError('Baseline duration must be positive')
    start, stop = map(float, window.removesuffix('s').split('_'))
    if stop <= start:
        raise ValueError('Response window must have positive duration')
    trials = pd.read_csv(Path(cfg.behavior_source)/'neural_trials.csv', float_precision='round_trip')
    trials = trials.loc[trials.window.eq(window)]
    units = pd.read_csv(source/'units.csv', dtype={'animal': str})
    keys = ['recording_id', 'source_unit_row']
    if trials.empty or units.duplicated(keys).any() or not units.ccf_acronym.isin(['CP', 'ACB']).all():
        raise ValueError('Require unique CP/ACB units and supported response trials')
    result = units[keys+['id', 'animal', 'ccf_acronym', 'label', 'hemisphere', 'decoder_label']].copy()
    for recording_id, group in result.groupby('recording_id'):
        local = trials.loc[trials.recording_id.eq(recording_id)]
        cues, outcomes = local.goCue_start_time.to_numpy(), local.outcome_time.to_numpy()
        with np.load(source/'cache'/f'{recording_id}_{window}.npz') as saved:
            np.testing.assert_array_equal(local.stored_trial_index, saved['stored_trial_index'])
            positions = pd.Index(saved['source_unit_row']).get_indexer(group.source_unit_row)
            if (positions < 0).any():
                raise ValueError('Neuron missing from response cache')
            responses = saved['response_hz'][:, positions]
            old_baseline = saved['baseline_hz'][:, positions]
        baseline = np.empty_like(responses)
        with Recording(Path(cfg.data_root)/(recording_id+'.h5')) as recording:
            origin = recording.info['origin_s']
            valid = np.zeros(len(local), bool)
            for left, right in recording.intervals('full')-origin:
                valid |= (cues-baseline_seconds >= left) & (cues <= right)
            if not valid.all():
                raise ValueError('Pre-cue baseline outside recorded data')
            np.testing.assert_array_equal(recording.units.iloc[group.source_unit_row].id.astype(str), group.id.astype(str))
            for col, neuron in enumerate(group.itertuples()):
                spikes = recording.spikes(int(neuron.source_unit_row))-origin
                cue_count = np.searchsorted(spikes, cues)
                baseline[:, col] = (cue_count-np.searchsorted(spikes, cues-baseline_seconds))/baseline_seconds
                # Check source-clock alignment against previously validated caches.
                previous = (cue_count-np.searchsorted(spikes, cues-cfg.baseline_before_cue_s))/cfg.baseline_before_cue_s
                observed = (np.searchsorted(spikes, outcomes+stop)-np.searchsorted(spikes, outcomes+start))/(stop-start)
                np.testing.assert_allclose(previous, old_baseline[:, col], atol=1e-10)
                np.testing.assert_allclose(observed, responses[:, col], atol=1e-10)
        changes = responses-baseline
        from src.experiments.tuning.matched_outcome_preferences import trial_block_intervals
        intervals = trial_block_intervals(changes, local, group.hemisphere.to_numpy(),
                                         repeats=bootstrap_repeats, block_trials=block_trials,
                                         seed=sorted(result.recording_id.unique()).index(recording_id))
        for name, values in intervals.items():
            result.loc[group.index, name] = values
        for hemisphere in group.hemisphere.unique():
            if hemisphere not in ['Left', 'Right']:
                raise ValueError('Unknown hemisphere')
            neurons = group.hemisphere.eq(hemisphere).to_numpy()
            rows = group.index[neurons]
            ipsi = local.animal_response.eq(0 if hemisphere == 'Left' else 1).to_numpy()
            for side, side_mask in [('ipsi', ipsi), ('contra', ~ipsi)]:
                masks = {'omission': local.rewarded.eq(0).to_numpy(), 'reward': local.rewarded.eq(1).to_numpy(),
                         'negative_rpe': local.negative_rpe_magnitude.gt(0).to_numpy(),
                         'positive_rpe': local.positive_rpe.gt(0).to_numpy()}
                for condition, mask in masks.items():
                    mask &= side_mask
                    if not mask.any():
                        raise ValueError('Empty trial condition')
                    prefix = f'{side}_{condition}'
                    result.loc[rows, prefix+'_change_hz'] = changes[mask][:, neurons].mean(axis=0)
                    result.loc[rows, prefix+'_response_hz'] = responses[mask][:, neurons].mean(axis=0)
                    result.loc[rows, prefix+'_baseline_hz'] = baseline[mask][:, neurons].mean(axis=0)
                    result.loc[rows, prefix+'_trials'] = int(mask.sum())
                    np.testing.assert_allclose(result.loc[rows, prefix+'_change_hz'],
                        result.loc[rows, prefix+'_response_hz']-result.loc[rows, prefix+'_baseline_hz'], atol=1e-10)
        print(f'{recording_id}: {len(group)} neurons, {len(local)} trial baselines recomputed', flush=True)
    fields = [f'{side}_{condition}_change_hz' for side in ['ipsi', 'contra']
              for condition in ['omission', 'reward', 'negative_rpe', 'positive_rpe']]
    if not np.isfinite(result[fields]).all().all():
        raise ValueError('Missing baseline-corrected responses')
    for side in ['ipsi', 'contra']:
        result[side+'_difference_hz'] = result[f'{side}_reward_change_hz']-result[f'{side}_omission_change_hz']
    result['contra_minus_ipsi_difference_hz'] = result.contra_difference_hz-result.ipsi_difference_hz
    output = source/f'baseline_{baseline_seconds:g}s_before_cue'
    output.mkdir(exist_ok=True)
    result.to_csv(output/f'neuron_condition_changes_{window}.csv', index=False)
    OmegaConf.save(OmegaConf.create(dict(source=str(source), response_window_s=[start, stop],
        baseline_relative_to_go_cue_s=[-baseline_seconds, 0.0], rpe_sign='strict; zero excluded',
        correction='subtract each trial baseline before condition averaging',
        bootstrap=dict(repeats=bootstrap_repeats, block_trials=block_trials,
                       interval_percentiles=[2.5, 97.5], seed='recording index'))), output/'config.yaml')
    plot(result, fields, window, output, color_by='cell_type')
    from src.experiments.tuning.matched_outcome_preferences import plot_matched
    plot_matched(result, output, window)
    print(f'Validated all {len(result)} neurons, {len(trials)} trials, and cached response/old-baseline counts.', flush=True)


def plot(frame, fields, window, output, color_by='recording'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    recordings = sorted(frame.recording_id.unique())
    palette = dict(zip(recordings, plt.get_cmap('tab20').colors))
    frame = frame.copy()
    if color_by == 'cell_type':
        frame['cell_type'] = frame.label.replace({'Unlabeled': 'Untagged'})
        palette = {'Untagged': '#B8BDC4', 'D1': '#287CB3', 'D2': '#DE8535'}
        if not frame.cell_type.isin(palette).all():
            raise ValueError('Unexpected cell-type label')
    elif color_by != 'recording':
        raise ValueError('Unknown color annotation')
    color_column = 'cell_type' if color_by == 'cell_type' else 'recording_id'
    values = frame[fields].to_numpy()
    low, high = np.floor(values.min()/5)*5, np.ceil(values.max()/5)*5
    pad = max((high-low)*.025, .5)
    limits = (low-pad, high+pad)
    shuffled = frame.iloc[np.random.default_rng(0).permutation(len(frame))]
    if color_by == 'cell_type':
        shuffled = shuffled.sort_values('cell_type', key=lambda x:x.ne('Untagged'), kind='stable')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.subplots_adjust(left=.065, right=.78, bottom=.07, top=.91, hspace=.25, wspace=.25)
    for row, (negative, positive, x_label, y_label) in enumerate([
        ('omission', 'reward', 'Omission', 'Reward'),
        ('negative_rpe', 'positive_rpe', 'Negative RPE', 'Positive RPE')]):
        for col, (side, side_label) in enumerate([('ipsi', 'Ipsilateral'), ('contra', 'Contralateral')]):
            ax = axes[row, col]
            ax.scatter(shuffled[f'{side}_{negative}_change_hz'], shuffled[f'{side}_{positive}_change_hz'],
                       c=shuffled[color_column].map(palette), s=13, alpha=.7, linewidths=0)
            ax.plot(limits, limits, '--', color='#666666', lw=.9, zorder=0)
            ax.axhline(0, color='#BBBBBB', lw=.7, zorder=0)
            ax.axvline(0, color='#BBBBBB', lw=.7, zorder=0)
            ax.set(xlim=limits, ylim=limits, aspect='equal',
                   xlabel=f'{x_label}: mean firing-rate change (Hz)',
                   ylabel=f'{y_label}: mean firing-rate change (Hz)',
                   title=f'{chr(65+2*row+col)}  {side_label}')
            ax.spines[['top', 'right']].set_visible(False)
    if color_by == 'cell_type':
        handles = [Line2D([], [], marker='o', ls='', color=palette[k], markersize=5,
                          label=f'{k} ({frame.cell_type.eq(k).sum():,})') for k in ['D1', 'D2', 'Untagged']]
    else:
        handles = [Line2D([], [], marker='o', ls='', color=palette[r], markersize=5,
                          label=f'{r.split("_")[0]} · {r.split("_")[1]} ({frame.recording_id.eq(r).sum()})')
                   for r in recordings]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.80, .5), frameon=False,
               title='Cell type' if color_by == 'cell_type' else 'Animal · recording date (neurons)', fontsize=10, title_fontsize=11)
    fig.suptitle(f'Baseline-corrected firing responses · {window.replace("_", "–")} after outcome', fontsize=19)
    suffix = '_cell_type' if color_by == 'cell_type' else ''
    path = output/f'outcome_and_rpe_meta{suffix}_{window}.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(f'Saved {path}', flush=True)
