"""Test synchronous, delayed, and slower coupling between population timing groups."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf


def smooth_centered(values, width):
    values = np.asarray(values, float)
    if width == 1:
        return values.copy()
    half = width // 2
    result = np.full_like(values, np.nan)
    for i in range(half, len(values)-half):
        local = values[i-half:i+half+1]
        if np.isfinite(local).sum() >= np.ceil(.8*width):
            result[i] = np.nanmean(local)
    return result


def correlation(x, y, lag=0):
    """Positive lag means x precedes y; use only pairs with finite values."""
    if lag > 0:
        x, y = x[:-lag], y[lag:]
    elif lag < 0:
        x, y = x[-lag:], y[:lag]
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 30:
        return np.nan
    a, b = x[keep]-x[keep].mean(), y[keep]-y[keep].mean()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denominator) if denominator > 1e-12 else np.nan


def residualize(y, controls):
    good = np.isfinite(y) & np.isfinite(controls).all(1)
    residual = np.full_like(y, np.nan)
    residual[good] = y[good] - controls[good] @ np.linalg.lstsq(controls[good], y[good], rcond=None)[0]
    return residual


def conditional_prediction(y, reference, controls, folds, alpha):
    """Compare history/behavior, concurrent reference, and disjoint past reference windows."""
    centers = np.arange(24, len(y))
    baseline = np.c_[y[centers-5], y[centers-10], controls[centers, 1:]]
    past = np.c_[reference[centers-5], reference[centers-10], reference[centers-20],
                 [np.mean(reference[i-24:i-4]) for i in centers]]
    designs = {'history_behavior': baseline,
               'plus_concurrent': np.c_[baseline, reference[centers]],
               'plus_past': np.c_[baseline, past],
               'plus_concurrent_and_past': np.c_[baseline, reference[centers], past]}
    # A common scoring mask makes the nested predictor sets comparable.
    good = np.isfinite(y[centers]) & np.isfinite(designs['plus_concurrent_and_past']).all(1)
    results, predictions = [], {}
    for name, design in designs.items():
        predicted = np.full(len(centers), np.nan)
        for test in np.array_split(np.arange(len(centers)), folds):
            train = good.copy()
            # Max feature history is 24 centers; response windows extend another 4 in total.
            train[max(0,test[0]-28):min(len(centers),test[-1]+29)] = False
            if train.sum() < 25:
                continue
            mean, scale = design[train].mean(0), design[train].std(0)
            scale[scale < 1e-12] = 1
            x = (design[train]-mean)/scale
            target = y[centers[train]]; mean_y = target.mean()
            coef = np.linalg.solve(x.T@x + alpha*np.eye(x.shape[1]), x.T@(target-mean_y))
            selected = test[good[test]]
            predicted[selected] = mean_y + ((design[selected]-mean)/scale)@coef
        predictions[name] = predicted
    scored = good & np.logical_and.reduce([np.isfinite(p) for p in predictions.values()])
    if scored.sum() < 50:
        return [], centers, predictions
    target = y[centers[scored]]
    total = np.sum((target-target.mean())**2)
    for name, predicted in predictions.items():
        results.append(dict(model=name, r2=1-np.sum((target-predicted[scored])**2)/total,
                            scored_windows=int(scored.sum())))
    return results, centers, predictions


def run(cfg):
    root, output = Path(cfg.source), Path(cfg.output)
    order = pd.read_csv(root/'row_order.csv')
    outcomes = ['rewarded','omission']; arrays, tables = {}, {}
    for outcome in outcomes:
        with np.load(root/'cache'/f'{outcome}_peak_timing.npz') as cache:
            np.testing.assert_array_equal(cache['unit_ids'][cache['row_order']],order.id)
            e = int(np.flatnonzero(cache['event_types']=='offset')[0])
            arrays[outcome] = cache['latency_s'][cache['row_order'],2:-2,e]
        tables[outcome] = pd.read_csv(root/f'{outcome}_trials.csv')
        if len(tables[outcome])-4 != arrays[outcome].shape[1]:
            raise ValueError('Trajectory/trial mismatch')
    coverage = np.stack([np.isfinite(arrays[o]).mean(1) for o in outcomes])
    eligible = (coverage>=float(cfg.minimum_coverage)).all(0)
    rank = np.arange(len(order)); midpoint = len(order)//2
    groups = {'lower':np.flatnonzero(eligible & (rank>=midpoint)),
              'upper':np.flatnonzero(eligible & (rank<midpoint))}
    metadata = order[['row_rank','id','ccf_acronym','label']].copy()
    metadata['eligible_both_outcomes'] = eligible
    metadata['group'] = np.where(rank>=midpoint,'lower','upper')
    for i,o in enumerate(outcomes):metadata[f'{o}_coverage']=coverage[i]
    bouts = pd.read_csv(root.parent.parent/'included_bouts.csv').groupby('trial_index').duration_s.mean()
    lags = np.arange(-int(cfg.max_lag),int(cfg.max_lag)+1)
    group_rows, curve_rows, neuron_rows, prediction_rows, robustness, delays = [],[],[],[],[],[]
    stored = {}
    for outcome in outcomes:
        z, table = arrays[outcome], tables[outcome]
        duration = table.trial_index.map(bouts).to_numpy()
        if not np.isfinite(duration).all():raise ValueError('Missing bout duration')
        behavior = np.c_[table.condition.str.startswith('right').astype(float),
                         table.chosen_reward_probability, duration]
        rolling = np.array([behavior[int(r.window_first_trial)-1:int(r.window_last_trial)].mean(0)
                            for r in table.itertuples()])[2:-2]
        means = {name:np.nanmean(z[rows],axis=0) for name,rows in groups.items()}
        missing = np.column_stack([1-np.isfinite(z[groups[name]]).mean(0) for name in ['lower','upper']])
        clock = np.linspace(-1,1,len(rolling))
        controls = np.c_[np.ones(len(clock)),clock,rolling,missing]
        adjusted = {name:residualize(values,controls) for name,values in means.items()}
        stored[outcome] = dict(means=means,adjusted=adjusted,table=table.iloc[2:-2].reset_index(drop=True))
        for i,r in enumerate(table.iloc[2:-2].itertuples()):
            group_rows.append(dict(outcome=outcome,outcome_trial=r.outcome_trial,pooled_trial=r.pooled_trial,
                recording_minute=r.onset_s/60,lower_s=means['lower'][i],upper_s=means['upper'][i],
                lower_residual_s=adjusted['lower'][i],upper_residual_s=adjusted['upper'][i]))
        for variant,series in [('raw',means),('behavior_adjusted',adjusted)]:
            for width in cfg.smoothing_widths:
                a=smooth_centered(series['lower'],int(width));b=smooth_centered(series['upper'],int(width))
                for lag in lags:
                    curve_rows.append(dict(outcome=outcome,variant=variant,smoothing_width=int(width),
                                           lag_trials=int(lag),r=correlation(a,b,int(lag))))
        # Non-overlapping five-trial estimates: keep every fifth center, retaining every phase separately.
        for phase in range(5):
            a=adjusted['lower'][phase::5];b=adjusted['upper'][phase::5]
            for step in range(-4,5):
                robustness.append(dict(outcome=outcome,phase=phase,lag_trials=5*step,
                                       r=correlation(a,b,step)))
        for lag in [5,10,20]:
            times=table.onset_s.to_numpy()[2:-2]
            seconds=times[lag:]-times[:-lag]
            delays.append(dict(outcome=outcome,lag_trials=lag,median_seconds=np.median(seconds),
                               q25_seconds=np.quantile(seconds,.25),q75_seconds=np.quantile(seconds,.75)))
        for direction,target,reference in [('lower_to_upper',means['upper'],means['lower']),
                                           ('upper_to_lower',means['lower'],means['upper'])]:
            results,_,_=conditional_prediction(target,reference,controls,int(cfg.folds),float(cfg.ridge_alpha))
            prediction_rows.extend(dict(outcome=outcome,target='population_mean',direction=direction,**r) for r in results)
        for unit_row in groups['upper']:
            target=z[unit_row]
            adjusted_target=residualize(target,controls)
            for width in cfg.smoothing_widths:
                a=smooth_centered(adjusted['lower'],int(width))
                b=smooth_centered(adjusted_target,int(width))
                correlations=np.array([correlation(a,b,int(lag)) for lag in lags])
                best=int(np.nanargmax(abs(correlations)))
                neuron_rows.append(dict(outcome=outcome,unit_id=int(order.id.iloc[unit_row]),
                    row_rank=int(unit_row+1),smoothing_width=int(width),
                    zero_r=correlations[lags==0][0],best_lag_trials=int(lags[best]),best_r=correlations[best]))
            results,_,_=conditional_prediction(target,means['lower'],controls,int(cfg.folds),float(cfg.ridge_alpha))
            prediction_rows.extend(dict(outcome=outcome,target=str(int(order.id.iloc[unit_row])),
                                        direction='lower_to_upper',**r) for r in results)
        print(f'{outcome}: reference {len(groups["lower"])} units; comparison {len(groups["upper"])} units; completed',flush=True)
    output.mkdir(parents=True,exist_ok=True)
    metadata.to_csv(output/'group_membership.csv',index=False)
    frames={name:pd.DataFrame(rows) for name,rows in [('population_trajectories',group_rows),
        ('lag_correlations',curve_rows),('individual_neuron_lags',neuron_rows),
        ('conditional_prediction',prediction_rows),('nonoverlapping_windows',robustness),('lag_elapsed_times',delays)]}
    for name,table in frames.items():table.to_csv(output/f'{name}.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    plot(output,frames,groups,cfg)
    (output/'methods.txt').write_text(
        f'Source: {root}. Bout-offset timing only; rewarded and omission analyzed separately with left/right pooled. '
        'Keep the existing chronological, centered five-trial trajectories, excluding two partial windows per end. '
        'Reference group is the lower half of the original fixed row order, ranks 160–318. Comparison is ranks '
        '1–159. These groups are visually motivated, not demonstrated leaders/followers. Original rank is '
        'descending average within-condition timing variance, so the lower half is not the largest-variance group. '
        f'Require >= {cfg.minimum_coverage:.0%} finite peaks in both outcomes and use the same neuron membership '
        'for both outcomes. Missing peaks are not replaced with zero. Group traces are mean finite peak latency.\n'
        'Lag r compares lower(t) with upper(t+lag): positive lag means the lower group precedes the upper. '
        f'Test +/-{cfg.max_lag} same-outcome trials. These are not consecutive trials of the full recording; '
        'lag_elapsed_times.csv reports their elapsed-time distribution. Raw and residualized correlations are '
        'both reported. Residualization uses intercept, linear outcome-trial rank, five-trial right-choice '
        'fraction, chosen-side probability, bout duration and both groups missing-peak fractions. It is an '
        'in-sample descriptive adjustment, not a causal isolation of neural interaction.\n'
        f'For timescale comparisons, symmetrically smooth both series using widths {list(cfg.smoothing_widths)} '
        'centers, requiring 80% defined samples. Symmetric smoothing adds no directional phase delay. '
        'The unsmoothed curve already uses the source five-trial response averaging. Values within +/-4 '
        'centers can share raw trials. Check non-overlapping source windows by taking every fifth center '
        'in each of five phases, without extra smoothing. Per-neuron strongest lags scan both signs and '
        'multiple scales, are exploratory, and are not labeled individually significant.\n'
        'Conditional prediction compares measured upper timing with its own values 5 and 10 trials earlier '
        'plus behavior/time/support controls; add current lower timing, past lower timing, or both. Past '
        'features are lower(t-5), lower(t-10), lower(t-20), and the causal mean lower(t-24:t-4), excluding '
        'the endpoint. The latter averages 20 prior centers and captures slower following. Also reverse '
        'population direction. These are conditional associations with observed history, not interventions '
        'or a strictly causal behavioral forecast (behavior and current response windows are centered).\n'
        f'Use {cfg.folds} contiguous outer test blocks, ridge alpha={cfg.ridge_alpha} on training-standardized '
        'features, training-only intercepts, and 28-center purges so training/test feature windows share no '
        'raw trials. Require 25 complete training rows and 50 jointly scored test rows; all four models '
        'score the same finite target rows. No hyperparameter or lag is selected by test performance. '
        'R2 uses pooled held-out error. Lagged-reference gain over the concurrent-reference model is the '
        'specific check for added past information. Per-neuron gains have no multiple-testing significance '
        'claim; negative or small gains can reflect limited power in this recording.\n')
    curves=frames['lag_correlations']
    for (outcome,variant,width),part in curves.groupby(['outcome','variant','smoothing_width']):
        best=part.loc[part.r.abs().idxmax()]
        print(outcome,variant,width,'peak lag',best.lag_trials,'r',round(best.r,3),'zero',round(part.loc[part.lag_trials.eq(0),'r'].iloc[0],3))
    print(frames['conditional_prediction'].query('target == "population_mean"').to_string(index=False))


def plot(output,frames,groups,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for row,outcome in enumerate(['rewarded','omission']):
        traces=frames['population_trajectories'].query('outcome == @outcome')
        ax=axes[row,0]
        ax.plot(traces.outcome_trial,traces.lower_s*1000,color='#d55e00',lw=1.4,label=f'Lower half ({len(groups["lower"])} units)')
        ax.plot(traces.outcome_trial,traces.upper_s*1000,color='#0072b2',lw=1.1,label=f'Upper half ({len(groups["upper"])} units)')
        ax.set(title=f'{outcome.title()} · group timing',xlabel='Trial within outcome',ylabel='Mean offset-relative peak (ms)')
        ax.axhline(0,color='#aaa',lw=.7);ax.legend(frameon=False,fontsize=9)
        ax=axes[row,1];curves=frames['lag_correlations']
        part=curves[curves.outcome.eq(outcome)&curves.smoothing_width.eq(1)]
        for variant,color,label in [('raw','#333','Raw'),('behavior_adjusted','#009e73','Behavior/time adjusted')]:
            sub=part[part.variant.eq(variant)];ax.plot(sub.lag_trials,sub.r,lw=2,color=color,label=label)
        ax.axvspan(-4,4,color='#ddd',alpha=.5,label='Overlapping five-trial windows')
        ax.axvline(0,color='#888',lw=.8);ax.axhline(0,color='#888',lw=.8)
        ax.set(title=f'{outcome.title()} · lag relationship',xlabel='Lag (same-outcome trials) · positive = lower leads upper',ylabel='Pearson r',ylim=(-.55,.85))
        ax.legend(frameon=False,fontsize=8)
    for ax in axes.ravel():ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Do shared timing shifts lead the rest of the population?',fontsize=17)
    fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(output/'population_lead_lag.png',dpi=int(cfg.dpi));plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,outcome in zip(axes,['rewarded','omission']):
        for width,color in zip(cfg.smoothing_widths,['#333','#0072b2','#d55e00']):
            part=curves[curves.outcome.eq(outcome)&curves.variant.eq('behavior_adjusted')&curves.smoothing_width.eq(width)]
            ax.plot(part.lag_trials,part.r,label=f'{width}-center symmetric average',color=color,lw=2)
        ax.set(title=outcome.title(),xlabel='Lag · positive = lower group leads upper group',ylabel='Adjusted timing correlation')
        ax.axhline(0,color='#999',lw=.8);ax.axvline(0,color='#999',lw=.8);ax.legend(frameon=False,fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Does the relationship emerge on a slower timescale?',fontsize=16)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(output/'slower_timescale_lags.png',dpi=int(cfg.dpi));plt.close(fig)
