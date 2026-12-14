"""Test strictly preceding reward history against bout-offset timing within outcomes."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.bout_event_peak_timing import peak_timing


def preceding_histories(audited, horizons):
    """Use prior choice trials, retaining unknown histories rather than skipping bad records."""
    choices = audited[audited.animal_response.isin([0, 1])].copy()
    if not choices.goCue_start_time.is_monotonic_increasing:
        raise ValueError('Behavioral trials are not chronological')
    known = choices.rewarded.where(choices.usable & choices.rewarded.isin([0, 1]))
    for count in horizons:
        name = f'previous_{count}_reward_fraction'
        choices[name] = known.shift(1).rolling(count, min_periods=count).mean()
        last_time = choices.outcome_time.shift(1).rolling(count, min_periods=count).max()
        if (choices[name].notna() & last_time.ge(choices.goCue_start_time)).any():
            raise ValueError('History contains an outcome not observed before the current cue')
    return choices


def evaluate(design, target, eligible, folds, purge):
    prediction = np.full(len(target), np.nan)
    for block in np.array_split(np.arange(len(target)), folds):
        train = eligible.copy()
        train[max(0, block[0]-purge):min(len(target), block[-1]+purge+1)] = False
        test = block[eligible[block]]
        beta = np.linalg.lstsq(design[train], target[train], rcond=None)[0]
        prediction[test] = design[test] @ beta
    valid = eligible & np.isfinite(prediction)
    if valid.sum() != eligible.sum():
        raise ValueError('Incomplete held-out predictions')
    total = np.sum((target[valid]-target[valid].mean())**2)
    return 1-np.sum((target[valid]-prediction[valid])**2)/total, prediction


def bootstrap_slope(design, target, eligible, repeats, block_length, rng):
    """Moving-block case bootstrap on the original chronological trial sequence."""
    n = len(target)
    estimates = []
    for _ in range(repeats):
        starts = rng.integers(0, n-block_length+1, int(np.ceil(n/block_length)))
        indices = (starts[:, None]+np.arange(block_length)).ravel()[:n]
        indices = indices[eligible[indices]]
        if len(indices) > design.shape[1]*3 and np.ptp(design[indices, -1]) > 0:
            estimates.append(np.linalg.lstsq(design[indices], target[indices], rcond=None)[0][-1])
    if len(estimates) < .95*repeats:
        raise ValueError('Too few valid bootstrap samples')
    return np.quantile(estimates, [.025, .975])


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    trials = pd.read_csv(source/'pooled_trials/trials.csv')
    original = OmegaConf.load(source/'config.yaml')
    with Recording(original.recording) as rec:
        audited, _ = audit_trials(rec)
    histories = preceding_histories(audited, list(cfg.horizons))
    for horizon in cfg.horizons:
        field = f'previous_{horizon}_reward_fraction'
        trials[field] = trials.trial_index.map(histories[field])
    matched = audited.loc[trials.trial_index]
    np.testing.assert_array_equal(matched.stored_trial_index, trials.stored_trial_index)
    trials['right'] = trials.condition.str.startswith('right').astype(float)
    trials['reward'] = trials.condition.str.endswith('_reward').astype(float)
    np.testing.assert_array_equal(matched.rewarded, trials.reward)
    np.testing.assert_array_equal(matched.animal_response, trials.right)
    bouts = pd.read_csv(source/'included_bouts.csv')
    trials['bout_duration_s'] = trials.trial_index.map(bouts.groupby('trial_index').duration_s.mean())
    trials['recording_time_scaled'] = np.linspace(-1, 1, len(trials))
    previous = pd.read_csv(source/'pooled_trials/task_association/neuron_associations.csv')
    with np.load(source/'cache/peak_timing.npz') as data:
        unit_ids = data['unit_ids']
        single, _ = peak_timing(data['trial_rate_hz'], data['offsets_s'])
        smoothed, conditions = data['latency_s'], data['conditions']
        events = data['event_types']
    event_index = list(events).index('offset')
    rng = np.random.default_rng(int(cfg.seed))
    associations, cv_rows, series_rows, smooth_rows, bootstrap_checks = [], [], [], [], []
    labels = ['omission', 'reward', 'left_omission', 'right_omission', 'left_reward', 'right_reward']
    for group in ['lower_half', 'all_neurons']:
        ids = previous[previous.group.eq(group) & previous.event.eq('offset')].unit_id.to_numpy()
        ui = pd.Index(unit_ids).get_indexer(ids)
        if (ui < 0).any():
            raise ValueError('Previously selected cohort missing from timing cache')
        values = single[:, ui, event_index]
        y = np.nanmean(values, axis=1)
        missing = 1-np.isfinite(values).mean(1)
        controls = np.c_[np.ones(len(trials)), trials.right, trials.recording_time_scaled,
                         trials.chosen_reward_probability, trials.bout_duration_s, missing]
        simple = np.c_[np.ones(len(trials)), trials.right]
        if not np.isfinite(controls).all() or not np.isfinite(y).all():
            raise ValueError('Undefined population response or control')
        for label in labels:
            subset = (trials.condition.str.endswith('_'+label).to_numpy() if label in ['omission','reward']
                      else trials.condition.eq(label).to_numpy())
            for horizon in cfg.horizons:
                h = trials[f'previous_{horizon}_reward_fraction'].to_numpy()
                eligible = subset & np.isfinite(h)
                design = np.c_[controls, h]
                beta = np.linalg.lstsq(design[eligible], y[eligible], rcond=None)[0]
                residual_y = y[eligible]-controls[eligible] @ np.linalg.lstsq(controls[eligible],y[eligible],rcond=None)[0]
                residual_h = h[eligible]-controls[eligible] @ np.linalg.lstsq(controls[eligible],h[eligible],rcond=None)[0]
                low, high = np.nan, np.nan
                if horizon == cfg.primary_horizon and (group == 'lower_half' or label in ['omission','reward']):
                    low, high = bootstrap_slope(design,y,eligible,int(cfg.bootstrap_repeats),int(cfg.bootstrap_block),rng)
                    if group == 'lower_half' and label in ['omission','reward']:
                        for block_length in [5,20]:
                            alt_low,alt_high=bootstrap_slope(design,y,eligible,int(cfg.bootstrap_repeats),block_length,rng)
                            bootstrap_checks.append(dict(group=group,outcome=label,block=block_length,
                                slope_low_ms=alt_low*1000,slope_high_ms=alt_high*1000))
                associations.append(dict(group=group,condition=label,horizon=horizon,neurons=len(ui),trials=int(eligible.sum()),
                    r=pearsonr(y[eligible],h[eligible]).statistic,
                    partial_r=pearsonr(residual_y,residual_h).statistic,slope_ms=beta[-1]*1000,
                    slope_low_ms=low*1000,slope_high_ms=high*1000))
                if label in ['omission','reward']:
                    for name,base in [('choice',simple),('controls',controls)]:
                        before,_=evaluate(base,y,eligible,int(cfg.folds),int(cfg.purge_trials))
                        after,_=evaluate(np.c_[base,h],y,eligible,int(cfg.folds),int(cfg.purge_trials))
                        cv_rows.append(dict(group=group,outcome=label,horizon=horizon,baseline=name,
                            baseline_r2=before,history_r2=after,delta_r2=after-before,trials=int(eligible.sum())))
        for i,row in trials.iterrows():
            series_rows.append(dict(group=group,trial_index=row.trial_index,stored_trial_index=row.stored_trial_index,
                pooled_trial=row.pooled_trial,condition=row.condition,offset_peak_s=y[i],missing_fraction=missing[i],
                **{f'previous_{h}_reward_fraction':row[f'previous_{h}_reward_fraction'] for h in cfg.horizons}))
        # Descriptive check on the original same-condition centered response windows.
        # Each constituent trial gets its own strictly preceding history before averaging.
        for c,condition in enumerate(conditions):
            tt=trials[trials.condition.eq(condition)].reset_index(drop=True)
            response=np.nanmean(smoothed[c,ui,:len(tt),event_index],axis=0)
            missing_smoothed=1-np.isfinite(smoothed[c,ui,:len(tt),event_index]).mean(0)
            base_values=tt[['recording_time_scaled','chosen_reward_probability','bout_duration_s']].to_numpy()
            base_window=np.array([base_values[max(0,j-2):min(len(tt),j+3)].mean(0) for j in range(len(tt))])
            control=np.c_[np.ones(len(tt)),base_window,missing_smoothed]
            for horizon in cfg.horizons:
                h=tt[f'previous_{horizon}_reward_fraction'].rolling(5,center=True,min_periods=5).mean().to_numpy()
                valid=np.isfinite(h)&np.isfinite(response)
                residual_y=response[valid]-control[valid]@np.linalg.lstsq(control[valid],response[valid],rcond=None)[0]
                residual_h=h[valid]-control[valid]@np.linalg.lstsq(control[valid],h[valid],rcond=None)[0]
                smooth_rows.append(dict(group=group,condition=condition,horizon=horizon,windows=int(valid.sum()),
                    r=pearsonr(response[valid],h[valid]).statistic,partial_r=pearsonr(residual_y,residual_h).statistic))
    output.mkdir(parents=True,exist_ok=True)
    frames={'history_associations':pd.DataFrame(associations),'history_cross_validation':pd.DataFrame(cv_rows),
            'trial_history_and_timing':pd.DataFrame(series_rows),'condition_window_sensitivity':pd.DataFrame(smooth_rows),
            'bootstrap_block_sensitivity':pd.DataFrame(bootstrap_checks)}
    for name,table in frames.items():table.to_csv(output/f'{name}.csv',index=False)
    trials.to_csv(output/'audited_trial_histories.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    plot(frames,output,cfg)
    (output/'methods.txt').write_text(
        'Primary question: on current omission trials, does a reward-rich prior history predict earlier (negative) bout-offset peaks?\n'
        f'Primary history: fraction rewarded among the preceding {cfg.primary_horizon} choice trials, '
        f'excluding the current trial. Sensitivity horizons: {list(cfg.horizons)}. '
        'Use the full canonical behavioral choice-trial sequence, including trials not represented in '
        'the neural/bout cache. No-response trials are not counted as omissions. Unknown or audit-invalid '
        'outcomes invalidate the entire affected history window; do not skip them and silently extend '
        'the history. Require a complete history and verify preceding outcome times are before current cue.\n'
        'Primary neural response: locate each neuron\'s peak in its current trial bout-aligned response '
        'curve (-0.5 to +0.5 s), using cached 100-ms bins and Gaussian sigma 100 ms. Multiple bouts '
        'are averaged within the current trial as before. NO averaging across trials for the primary '
        'analysis, so later neural responses cannot contaminate the target. Flat or disjoint tied peaks '
        'remain undefined. Use the same fixed lower-half (99) and full-population (182) offset cohorts '
        'from the prior >=80% pooled-window coverage selection; no selection on history association. '
        'Average finite individual neuron peaks to obtain the population response; include missing-peak '
        'fraction as a control. The lower-half selection remains exploratory.\n'
        'Fit within current omission or reward, and separately within all four choice/outcome pairs. '
        'Controls: intercept, current side, linear chronological trial rank, current chosen-side '
        'scheduled reward probability, current-trial mean bout duration, missing-peak fraction. '
        'Constant current-side terms in individual-condition fits are harmless redundant columns; '
        'lstsq supplies the same history coefficient as dropping them. Report raw and partial '
        'Pearson r; the history slope is milliseconds per change from prior reward fraction 0 to 1. '
        'Duration adjustment may remove mediated associations; unadjusted correlations and choice-only '
        'models are also reported. No claim of causality.\n'
        f'For the primary history, {cfg.bootstrap_repeats} moving-block bootstrap resamples with '
        f'{cfg.bootstrap_block}-trial blocks produce percentile 95% intervals for the adjusted slope; '
        'resample the original chronological neural-trial sequence before selecting current outcome. '
        'Repeat lower-half omission/reward intervals with 5- and 20-trial blocks. These intervals are '
        'exploratory and not corrected for the diagnostic horizons or subgroups.\n'
        f'Prediction: {cfg.folds} outer contiguous whole-trial blocks, with +/-{cfg.purge_trials} '
        'trial centers purged from training around test blocks. Fit separate current-outcome models '
        'and compare choice-only and full-control baselines against the same baselines plus history '
        'on identical eligible trials. Report held-out R2 and its change. Histories use only outcomes '
        'available before each test trial; such behavioral information can come from earlier test '
        'trials because it is already observed then. All models are retrospective within-session '
        'association analyses, not prospectively validated behavior predictions.\n'
        'Smoothed sensitivity: revisit the original four condition-separated centered five-trial '
        'peak series. Average each constituent trial\'s strictly preceding history across the same '
        'five trials before correlating; require all five histories available. Match time/probability/'
        'duration controls similarly. This is only a window-level descriptive check: centered '
        'windows themselves include trials after the center, so it is not evidence of a causal '
        'history effect at that center. Primary conclusions use unsmoothed trial responses.\n')
    print(frames['history_associations'].query('group == "lower_half" and horizon == 5').round(4).to_string(index=False))
    print('\nPRIMARY CV\n'+frames['history_cross_validation'].query('group == "lower_half" and horizon == 5').round(4).to_string(index=False))
    print('\nCONDITION WINDOW CHECK\n'+frames['condition_window_sensitivity'].query('group == "lower_half" and horizon == 5').round(4).to_string(index=False))


def plot(frames,output,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    data=frames['trial_history_and_timing'];data=data[data.group.eq('lower_half')]
    stats=frames['history_associations'];stats=stats[stats.group.eq('lower_half')]
    cv=frames['history_cross_validation'];cv=cv[cv.group.eq('lower_half')&cv.horizon.eq(cfg.primary_horizon)]
    colors={'omission':'#d55e00','reward':'#009e73'}
    fig,axes=plt.subplots(2,2,figsize=(14,10))
    rng=np.random.default_rng(cfg.seed)
    for ax,outcome in zip(axes[0],['omission','reward']):
        field=f'previous_{cfg.primary_horizon}_reward_fraction'
        part=data[data.condition.str.endswith('_'+outcome)].dropna(subset=[field])
        row=stats[stats.condition.eq(outcome)&stats.horizon.eq(cfg.primary_horizon)].iloc[0]
        ax.scatter(part[field]+rng.uniform(-.012,.012,len(part)),part.offset_peak_s*1000,
                   c=colors[outcome],s=16,alpha=.28,linewidths=0)
        means=part.groupby(field).offset_peak_s.agg(['mean','size'])
        ax.plot(means.index,means['mean']*1000,color=colors[outcome],lw=2,marker='o',label='Mean at each history value')
        ax.axhline(0,color='#aaa',lw=.8)
        ax.set(xlabel='Reward fraction in previous five choice trials',ylabel='Current-trial mean offset peak (ms)',
               title=f'Current {outcome} · {len(part)} trials',xlim=(-.04,1.04),ylim=(-320,320))
        ax.text(.03,.97,f'Raw r = {row.r:.2f} · Adjusted r = {row.partial_r:.2f}\n'
                f'Adjusted slope: {row.slope_ms:.0f} ms [95% interval {row.slope_low_ms:.0f}, {row.slope_high_ms:.0f}]',
                transform=ax.transAxes,va='top',fontsize=10)
        ax.legend(frameon=False,fontsize=9,loc='lower right')
    ax=axes[1,0]
    for outcome,color in colors.items():
        part=stats[stats.condition.eq(outcome)]
        ax.plot(part.horizon,part.partial_r,color=color,marker='o',label=f'Current {outcome}')
    ax.axhline(0,color='#777',lw=.8);ax.set(xlabel='Number of preceding choice trials',
        ylabel='Adjusted history–timing correlation',title='Does a different history length reveal the effect?',
        xticks=list(cfg.horizons),ylim=(-.35,.35));ax.legend(frameon=False)
    ax=axes[1,1]
    for i,(outcome,color) in enumerate(colors.items()):
        part=cv[cv.outcome.eq(outcome)].set_index('baseline').loc[['choice','controls']]
        ax.bar(np.arange(2)+(i-.5)*.34,part.delta_r2,width=.34,color=color,label=f'Current {outcome}')
    ax.axhline(0,color='#777',lw=.8);ax.set(xticks=[0,1],xticklabels=['Choice baseline','Choice + time + probability\n+ bout duration + missingness'],
        ylabel='Change in held-out R² after adding history',title='Does preceding-five-trial history improve prediction?')
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False,fontsize=9)
    for ax in axes.ravel():ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Does recent reward history explain bout-offset timing?',fontsize=18,y=.98)
    fig.text(.5,.935,'99 neurons from the lower half · Current-trial neural responses · History excludes current and future outcomes',ha='center',fontsize=11)
    fig.text(.5,.025,'History is tested separately within current outcomes. Scatter x positions are jittered; lines show observed means.\n'
             'Intervals use a moving-block bootstrap. Held-out predictions use chronological trial blocks.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.075,1,.91]);fig.savefig(output/'recent_reward_history_offset.png',dpi=int(cfg.dpi),facecolor='white');plt.close(fig)
