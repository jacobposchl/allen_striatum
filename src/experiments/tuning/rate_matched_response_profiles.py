"""Observed whole-profile comparisons controlling mean rate and recording strata."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment


CONDITIONS = ['Ipsi · reward', 'Contra · reward', 'Ipsi · omission', 'Contra · omission']


def match_score_extremes(units, scores, quantiles, maximum_ratio):
    """Maximize valid one-to-one pairs, then minimize their log-rate differences."""
    rates = units.behavior_rate_hz.to_numpy()
    strata_fields = ['recording_id', 'ccf_acronym', 'hemisphere', 'decoder_label']
    strata = units[strata_fields].astype(str).agg('|'.join, axis=1).to_numpy()
    lower, upper = np.quantile(scores, quantiles)
    if not lower < upper or maximum_ratio <= 1:
        raise ValueError('Require separated score tails and a rate ratio greater than one')
    low = np.flatnonzero((scores <= lower)&(rates > 0))
    high = np.flatnonzero((scores >= upper)&(rates > 0))
    distance = np.abs(np.log(rates[low, None]/rates[high][None, :]))
    valid = (strata[low, None] == strata[high][None, :]) & (distance <= np.log(maximum_ratio))
    # This cost exceeds the sum of all feasible distances, prioritizing pair count.
    penalty = (min(len(low), len(high))+1)*(np.log(maximum_ratio)+1)
    first, second = linear_sum_assignment(np.where(valid, distance, penalty))
    keep = valid[first, second]
    left, right = low[first[keep]], high[second[keep]]
    if len(left) < 2:
        raise ValueError('Insufficient matched pairs')
    ratio = np.maximum(rates[left], rates[right])/np.minimum(rates[left], rates[right])
    if len(np.unique(np.r_[left, right])) != 2*len(left):
        raise ValueError('A unit occurs more than once within a component comparison')
    np.testing.assert_array_equal(strata[left], strata[right])
    if (ratio > maximum_ratio+1e-12).any():
        raise ValueError('Rate matching exceeded its tolerance')
    return left, right, ratio, lower, upper


def plot_group_profiles(comparisons, profiles, time, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(len(comparisons), 4, figsize=(17, 13), layout='constrained', sharex=True)
    profile_rows = []
    for row, comparison in enumerate(comparisons):
        component, low, high = comparison['pc'], comparison['low'], comparison['high']
        for column, condition in enumerate(CONDITIONS):
            ax = axes[row, column]
            for label, indices, color in [('Low score', low, '#287CB3'), ('High score', high, '#DE8535')]:
                values = profiles[indices, column]
                mean, spread = values.mean(0), values.std(0, ddof=1)
                ax.fill_between(time, mean-spread, mean+spread, color=color, alpha=.12, linewidth=0)
                ax.plot(time, mean, color=color, lw=2)
                profile_rows.extend(dict(pc=component, score_group=label, condition=condition,
                    time_s=t, mean_change_hz=m, std_across_units_hz=s, units=len(indices))
                    for t, m, s in zip(time, mean, spread))
            ax.axhline(0, color='#AAAAAA', lw=.7)
            ax.spines[['top', 'right']].set_visible(False)
            if row == 0:
                ax.set_title(condition)
            if column == 0:
                ax.set_ylabel(f'PC{component} · {len(low)} pairs\nChange from baseline (Hz)')
            if row == len(comparisons)-1:
                ax.set_xlabel('Time from go cue (s)')
        lower = min(ax.get_ylim()[0] for ax in axes[row])
        upper = max(ax.get_ylim()[1] for ax in axes[row])
        for ax in axes[row]:
            ax.set_ylim(lower, upper)
    handles = [Line2D([], [], color=c, lw=2, label=l) for c, l in [('#287CB3', 'Low PC score'), ('#DE8535', 'High PC score')]]
    handles.append(Patch(color='#777777', alpha=.15, label='±1 SD across units'))
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('Observed response curves at matched mean firing rates', fontsize=18)
    fig.savefig(output/'matched_population_profiles.png', dpi=180, facecolor='white')
    plt.close(fig)
    pd.DataFrame(profile_rows).to_csv(output/'matched_condition_profiles.csv', index=False)


def plot_individual_profiles(comparisons, units, profiles, time, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ['#287C61', '#287C61', '#9655A0', '#9655A0']
    styles = ['-', '--', '-', '--']
    fig, axes = plt.subplots(len(comparisons), 2, figsize=(13, 13), layout='constrained', sharex=True)
    selections = []
    for row, comparison in enumerate(comparisons):
        low, high = comparison['low'], comparison['high']
        rates = np.sqrt(units.iloc[low].behavior_rate_hz.to_numpy()*units.iloc[high].behavior_rate_hz.to_numpy())
        candidates = np.flatnonzero(units.iloc[low].decoder_label.eq('sua').to_numpy())
        if not len(candidates):
            candidates = np.arange(len(low))
        # Select a typical-rate single-unit pair without choosing by curve appearance.
        pair = candidates[np.argmin(np.abs(np.log(rates[candidates])-np.median(np.log(rates))))]
        for column, (index, label) in enumerate([(low[pair], 'Low score'), (high[pair], 'High score')]):
            neuron = units.iloc[index]
            ax = axes[row, column]
            for curve, color, style in zip(profiles[index], colors, styles):
                ax.plot(time, curve, color=color, ls=style, lw=1.6)
            ax.axhline(0, color='#AAAAAA', lw=.7)
            session = ' · '.join(neuron.recording_id.split('_')[:2])
            ax.set_title(f'PC{comparison["pc"]} · {label} · mean FR {neuron.behavior_rate_hz:.2f} Hz\n'
                         f'{session} · unit {neuron.id}', fontsize=10)
            ax.spines[['top', 'right']].set_visible(False)
            if column == 0:
                ax.set_ylabel('Change from baseline (Hz)')
            if row == len(comparisons)-1:
                ax.set_xlabel('Time from go cue (s)')
            selections.append(dict(pc=comparison['pc'], score_group=label, recording_id=neuron.recording_id,
                source_unit_row=neuron.source_unit_row, id=neuron.id, mean_rate_hz=neuron.behavior_rate_hz,
                score=comparison['scores'][index], sorting=neuron.decoder_label,
                selection='single-unit matched pair closest to overall median matched log-rate'))
        limits = (min(ax.get_ylim()[0] for ax in axes[row]), max(ax.get_ylim()[1] for ax in axes[row]))
        for ax in axes[row]:
            ax.set_ylim(limits)
    handles = [Line2D([], [], color=c, ls=s, label=l) for c, s, l in zip(colors, styles, CONDITIONS)]
    fig.legend(handles=handles, loc='outside lower center', ncol=4, frameon=False)
    fig.suptitle('Individual neurons · matched mean firing rate · observed trial averages', fontsize=17)
    fig.savefig(output/'matched_individual_profiles.png', dpi=180, facecolor='white')
    plt.close(fig)
    pd.DataFrame(selections).to_csv(output/'individual_examples.csv', index=False)


def run(cfg):
    import matplotlib
    matplotlib.use('Agg')

    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    original_cfg = OmegaConf.load(source/'config.yaml')
    units = pd.read_csv(source/'neuron_coordinates.csv', float_precision='round_trip')
    features = pd.read_csv(source/'response_features.csv', float_precision='round_trip')
    scores = pd.read_csv(source/'pca_comparison/umap_first10/neuron_coordinates.csv', float_precision='round_trip')
    scores = scores.loc[scores.representation.eq(cfg.representation)].reset_index(drop=True)
    keys = ['recording_id', 'source_unit_row']
    np.testing.assert_array_equal(units[keys], features[keys])
    np.testing.assert_array_equal(units[keys], scores[keys])
    profiles = features.drop(columns=keys).to_numpy().reshape(len(units), 4, -1)
    if not np.isfinite(profiles).all():
        raise ValueError('Nonfinite response profiles')
    time = (np.arange(profiles.shape[-1])+.5)*original_cfg.bin_seconds
    comparisons, summary, pair_rows = [], [], []
    for pc in cfg.components:
        values = scores[f'PC{pc}'].to_numpy()
        low, high, ratio, lower, upper = match_score_extremes(units, values, list(cfg.score_quantiles), cfg.maximum_rate_ratio)
        comparisons.append(dict(pc=pc, low=low, high=high, scores=values))
        summary.append(dict(pc=pc, matched_pairs=len(low), sessions=units.iloc[low].recording_id.nunique(),
            low_score_threshold=lower, high_score_threshold=upper,
            median_rate_low_hz=units.iloc[low].behavior_rate_hz.median(),
            median_rate_high_hz=units.iloc[high].behavior_rate_hz.median(),
            median_rate_ratio=np.median(ratio), maximum_rate_ratio=ratio.max()))
        for index, (first, second) in enumerate(zip(low, high)):
            a, b = units.iloc[first], units.iloc[second]
            pair_rows.append(dict(pc=pc, pair=index, recording_id=a.recording_id, region=a.ccf_acronym,
                hemisphere=a.hemisphere, sorting=a.decoder_label,
                low_source_unit_row=a.source_unit_row, high_source_unit_row=b.source_unit_row,
                low_rate_hz=a.behavior_rate_hz, high_rate_hz=b.behavior_rate_hz,
                low_score=values[first], high_score=values[second], rate_ratio=ratio[index]))
        print(f'PC{pc}: {len(low)} matched pairs in {summary[-1]["sessions"]} sessions', flush=True)
    pd.DataFrame(summary).to_csv(output/'matching_summary.csv', index=False)
    pd.DataFrame(pair_rows).to_csv(output/'matched_pairs.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    plot_group_profiles(comparisons, profiles, time, output)
    plot_individual_profiles(comparisons, units, profiles, time, output)
    print(pd.DataFrame(summary).round(4).to_string(index=False), flush=True)
    print(f'Saved original-Hz response curves to {output}', flush=True)
