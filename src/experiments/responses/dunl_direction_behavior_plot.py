"""Behavior-linked response timing and independent-trial predictive summaries."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def draw(output, data, results, cv, units, counts, times):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    # Two robust vertical units with replicated latency effects; original strong example as comparison.
    examples = [238, 239, 163]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout='constrained')
    curve_rows = []
    for column, uid in enumerate(examples):
        trials = data[data.unit_index.eq(uid)].copy()
        responded = trials[trials.reaction_time_s.notna()].sort_values('reaction_time_s')
        unit = units[units.unit_index.eq(uid)].iloc[0]
        q = results[(results.unit_index == uid) & (results.signal == 'Spikes')
                    & (results.group == 'Response latency')].q.iloc[0]
        score = trials.spike_shape_score
        normalized = (responded.spike_shape_score - score.mean()) / score.std()
        ax = axes[0, column]
        for condition, color in [('Reward', '#368c72'), ('Omission', '#885fa5')]:
            take = responded.condition.eq(condition)
            ax.scatter(1000 * responded.loc[take, 'reaction_time_s'], normalized[take],
                       color=color, s=22, alpha=.75, linewidths=0, label=condition)
        ax.set(title=f'Unit {uid} · {unit.label} · {unit.ccf_acronym}\nRaw-spike latency q = {q:.3f}',
               xlabel='Response latency (ms)', ylabel='Spike response-axis score (SD)')
        if column == 0:
            ax.legend(frameon=False, fontsize=8)
        number = int(np.ceil(len(responded) / 4))
        ax = axes[1, column]
        for label, group, color in [('Fast', responded.head(number), '#527e99'),
                                    ('Slow', responded.tail(number), '#b8763d')]:
            curves = gaussian_filter1d(counts[group.cache_row.to_numpy()].astype(float) / .05, 2, axis=1)
            mean = curves.mean(axis=0)
            sem = curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
            latency = group.reaction_time_s.median()
            ax.plot(times, mean, color=color, label=f'{label}: {1000*latency:.0f} ms', lw=1.7)
            ax.fill_between(times, np.maximum(mean - sem, 0), mean + sem, color=color, alpha=.15)
            ax.axvline(latency, color=color, ls=':', lw=.9)
            for time, rate in zip(times, mean):
                curve_rows.append(dict(unit_index=uid, response_group=label, time_s=time,
                                       rate_hz=rate, trials=len(group), median_response_latency_s=latency))
        ax.axvline(0, color='.5', lw=.8)
        ax.set(xlabel='Time from go cue (s)', ylabel='Observed firing rate (Hz)',
               xlim=(-.5, 2 if uid in [238, 239] else 5), ylim=(0, None))
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.grid(alpha=.12)
        ax.set_axisbelow(True)
    fig.savefig(output / 'behavior_linked_response_timing.png', dpi=190)
    plt.close(fig)
    pd.DataFrame(curve_rows).to_csv(output / 'fast_slow_spike_curves.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), layout='constrained')
    q = results[results.group.eq('All')].pivot(index='unit_index', columns='signal', values='q')
    prediction = cv[cv.model.eq('All')].pivot(index='unit_index', columns='signal', values='improvement_over_time')
    confirmed = q.lt(.05).all(axis=1)
    ax = axes[0]
    ax.scatter(100 * prediction.Reconstruction, 100 * prediction.Spikes,
               c=np.where(confirmed.reindex(prediction.index), '#368c72', '.7'), s=30)
    ax.axhline(0, color='.5', lw=.8)
    ax.axvline(0, color='.5', lw=.8)
    for uid in [238, 239, 163, 794]:
        ax.annotate(str(uid), (100 * prediction.loc[uid, 'Reconstruction'], 100 * prediction.loc[uid, 'Spikes']),
                    xytext=(4, 4), textcoords='offset points', fontsize=8)
    ax.set(xlabel='Reconstruction: prediction-error reduction (%)',
           ylabel='Raw spikes: prediction-error reduction (%)', title=f'Behavior model · {len(prediction)} units')
    ax = axes[1]
    groups = ['All', 'Task', 'Response latency', 'Licking']
    for offset, signal, color in [(-.18, 'Reconstruction', '#527e99'), (.18, 'Spikes', '#b8763d')]:
        subset = results[results.signal.eq(signal)]
        significant = [int(subset[subset.group.eq(group)].q.lt(.05).sum()) for group in groups]
        ax.bar(np.arange(4) + offset, significant, width=.36, color=color, label=signal)
    ax.set(xticks=np.arange(4), xticklabels=['Combined', 'Task', 'Response\nlatency', 'Licking'],
           ylabel='Units with association (FDR < 0.05)', title='Each group controls the other predictors')
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.12)
        ax.set_axisbelow(True)
    fig.savefig(output / 'behavior_association_summary.png', dpi=190)
    plt.close(fig)
