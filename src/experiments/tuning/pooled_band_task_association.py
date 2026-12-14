"""Relate pooled population peak-timing bands to choice/outcome window composition."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import pearsonr


def blocked_prediction(design, target, folds=5, purge=4):
    predictions = np.full(len(target), np.nan)
    for test in np.array_split(np.arange(len(target)), folds):
        train = np.ones(len(target), bool)
        train[max(0, test[0] - purge):min(len(target), test[-1] + purge + 1)] = False
        valid = train & np.isfinite(target)
        coefficients = np.linalg.lstsq(design[valid], target[valid], rcond=None)[0]
        predictions[test] = design[test] @ coefficients
    keep = np.isfinite(target) & np.isfinite(predictions)
    total = np.sum((target[keep] - target[keep].mean()) ** 2)
    r2 = 1 - np.sum((target[keep] - predictions[keep]) ** 2) / total
    return predictions, r2


def run(cfg):
    root, output = Path(cfg.source), Path(cfg.output)
    trials = pd.read_csv(root / 'trials.csv')
    with np.load(root / 'cache/peak_timing.npz') as cache:
        latency = cache['latency_s'][cache['row_order']]
        ids = cache['unit_ids'][cache['row_order']]
        events = cache['event_types']
    order = pd.read_csv(root / 'row_order.csv')
    np.testing.assert_array_equal(ids, order.id)
    if latency.shape[1] != len(trials):
        raise ValueError('Trial/cache mismatch')
    bouts = pd.read_csv(root.parent / 'included_bouts.csv')
    durations = bouts.groupby('trial_index').duration_s.mean()
    trials['bout_duration_s'] = trials.trial_index.map(durations)
    if trials.bout_duration_s.isna().any():
        raise ValueError('Missing bout duration')
    choice = np.where(trials.condition.str.startswith('right'), 1., -1.)
    reward = np.where(trials.condition.str.endswith('_reward'), 1., -1.)
    raw = np.column_stack([choice, reward, choice * reward,
                           trials.chosen_reward_probability, trials.bout_duration_s])
    rolling = np.array([raw[int(row.window_first_trial)-1:int(row.window_last_trial)].mean(0)
                        for row in trials.itertuples()])
    full = trials.window_trial_count.eq(5).to_numpy()
    if not np.array_equal(np.flatnonzero(full), np.arange(2, len(trials) - 2)):
        raise ValueError('Expected contiguous full five-trial windows')
    z = latency[:, full]
    original_trials = trials.loc[full].reset_index(drop=True)
    x, central = rolling[full], raw[full, :3]
    clock = np.linspace(-1, 1, full.sum())
    time_terms = np.column_stack([clock, clock**2, clock**3])
    base = np.ones((len(clock), 1))
    population, associations, models, neurons, robustness, predictions = [], [], [], [], [], {}
    groups = {'all_neurons': np.arange(len(ids)), 'lower_half': np.arange(len(ids)//2, len(ids))}
    for group, rows in groups.items():
        for e, event in enumerate(events):
            rates = z[rows, :, e]
            coverage = np.isfinite(rates).mean(1)
            retained = rows[coverage >= float(cfg.minimum_coverage)]
            series = np.nanmean(z[retained, :, e], axis=0)
            raw_mean = np.nanmean(rates, axis=0)
            missing = 1 - np.isfinite(z[retained, :, e]).mean(0)
            control = np.column_stack([base, time_terms, x[:, 3:], missing])
            designs = {'choice': np.c_[base, x[:, 0]], 'outcome': np.c_[base, x[:, 1]],
                       'choice_outcome': np.c_[base, x[:, :2]],
                       'choice_outcome_interaction': np.c_[base, x[:, :3]],
                       'central_choice_outcome_interaction': np.c_[base, central],
                       'time_probability_duration_missing': control,
                       'controls_plus_outcome': np.c_[control, x[:, 1]],
                       'controls_plus_choice_outcome_interaction': np.c_[control, x[:, :3]]}
            for model, design in designs.items():
                predicted, r2 = blocked_prediction(design, series, int(cfg.folds), 4)
                models.append(dict(group=group, event=event, model=model, r2=r2, units=len(retained)))
                predictions[group, event, model] = predicted
            full_coefficients = np.linalg.lstsq(designs['choice_outcome_interaction'], series, rcond=None)[0]
            predicted_full = designs['choice_outcome_interaction'] @ full_coefficients
            for index, row in original_trials.iterrows():
                population.append(dict(group=group, event=event, pooled_trial=row.pooled_trial,
                    series_s=series[index], all_group_units_mean_s=raw_mean[index], missing_fraction=missing[index],
                    fraction_right=(x[index, 0]+1)/2, fraction_reward=(x[index, 1]+1)/2,
                    interaction=x[index, 2], bout_duration_s=x[index, 4],
                    outcome_prediction_s=predictions[group, event, 'outcome'][index],
                    choice_prediction_s=predictions[group, event, 'choice'][index],
                    full_prediction_s=predictions[group, event, 'choice_outcome_interaction'][index]))
            for j, variable in enumerate(['choice', 'outcome', 'choice_outcome_interaction']):
                observed = pearsonr(series, x[:, j]).statistic
                shifts = np.arange(5, len(series)-4)
                shifted = np.array([pearsonr(series, np.roll(x[:, j], shift)).statistic for shift in shifts])
                phase_fraction = (1 + np.sum(abs(shifted) >= abs(observed))) / (1 + len(shifts))
                resid_y = series - control @ np.linalg.lstsq(control, series, rcond=None)[0]
                resid_x = x[:, j] - control @ np.linalg.lstsq(control, x[:, j], rcond=None)[0]
                associations.append(dict(group=group, event=event, variable=variable, units=len(retained),
                    r=observed, phase_reference_fraction=phase_fraction, circular_shifts=len(shifts),
                    partial_r_controls=pearsonr(resid_y, resid_x).statistic,
                    full_model_coefficient_ms=full_coefficients[j+1]*1000))
                for phase in range(5):
                    pick=np.arange(phase,len(series),5)
                    robustness.append(dict(group=group,event=event,check='nonoverlapping_windows',
                        variable=variable,phase=phase,r=pearsonr(series[pick],x[pick,j]).statistic,n=len(pick)))
                robustness.append(dict(group=group,event=event,check='all_group_units',variable=variable,
                                       phase=-1,r=pearsonr(raw_mean,x[:,j]).statistic,n=len(series)))
            for unit_row in retained:
                values=z[unit_row,:,e];valid=np.isfinite(values)
                b=np.linalg.lstsq(np.c_[base,x[:,:3]][valid],values[valid],rcond=None)[0]
                neurons.append(dict(group=group,event=event,unit_id=int(ids[unit_row]),row_rank=int(unit_row+1),
                    region=order.ccf_acronym.iloc[unit_row],label=order.label.iloc[unit_row],
                    coverage=valid.mean(),choice_r=pearsonr(values[valid],x[valid,0]).statistic,
                    outcome_r=pearsonr(values[valid],x[valid,1]).statistic,
                    choice_coefficient_ms=b[1]*1000,outcome_coefficient_ms=b[2]*1000,
                    interaction_coefficient_ms=b[3]*1000))
    output.mkdir(parents=True,exist_ok=True)
    tables={'population_time_series':population,'task_associations':associations,'cross_validated_models':models,
            'neuron_associations':neurons,'robustness_checks':robustness}
    frames={name:pd.DataFrame(rows) for name,rows in tables.items()}
    for name,table in frames.items():table.to_csv(output/f'{name}.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    plot(cfg,output,original_trials,z,frames,choice[full],reward[full])
    (output/'methods.txt').write_text(
        'Question: do the visible pooled peak-latency bands correspond to choice, reward/omission, or their interaction?\n'
        f'Use the existing pooled five-trial cache, without changing peaks or row order: {root}. '
        'Exclude the two partial windows at each end. Analyze all neurons and the visually identified '
        'lower half of the original row order (ranks 160–318). The lower-half analysis is exploratory '
        'because the group was selected after viewing the heatmap.\n'
        f'For each event/group, retain neurons with finite peaks in at least {cfg.minimum_coverage:.0%} '
        'of full windows; average finite latencies equally across retained neurons per window. '
        'This is a population-average timing signal, not variance explained for individual neurons. '
        'Also report associations with all group neurons included, and every fifth window for all '
        'five phases so windows in each sensitivity sequence do not overlap.\n'
        'Code choice as left=-1/right=+1 and outcome omission=-1/reward=+1. Average each code and '
        'their trial-level product over the exact five trials used to compute each neural column. '
        'The interaction is mean(choice*reward), not product of window means. The three columns '
        'parameterize the four trial-type fractions with an intercept. A separate central-trial '
        'model uses only the choice/outcome of the center trial.\n'
        f'OLS models use {cfg.folds} chronological held-out blocks; purge +/-4 centers around held-out '
        'blocks so training and test firing-response windows share no trials. Pool held-out squared '
        'errors for R2, relative to total signal variation. Models compare choice, outcome, both, '
        'and both plus interaction. No model-selection-based p-values or neuron-level significance '
        'claims. Extra controls are cubic trial rank, window-mean chosen-side scheduled probability, '
        'window-mean bout duration, and fraction of missing neuron peaks. Partial correlations '
        'residualize both variables against these controls on the complete series and are descriptive.\n'
        'For an exploratory timing-alignment reference, circularly shift a window predictor relative '
        'to the population series through every shift with circular distance >=5. Report add-one '
        'fractions exceeding the observed absolute Pearson correlation. These are unadjusted phase '
        'reference fractions, not confirmatory p-values: stationarity/wraparound assumptions and '
        'selection after viewing the figure limit inference.\n'
        'Correlation does not identify a causal reward effect. Reward/outcome, bout duration, movement '
        'and local trial mixture can covary. Response curves are pooled before peak extraction, '
        'which is nonlinear; the composition model is a descriptive approximation. These analyses '
        'do not establish true periodicity.\n')
    print(frames['task_associations'].round(4).to_string(index=False))
    print('\nMODEL R2\n'+frames['cross_validated_models'].round(4).to_string(index=False))
    print('\nLOWER-HALF NEURON OUTCOME CORRELATIONS')
    a=frames['neuron_associations'];a=a[a.group.eq('lower_half')]
    for event,g in a.groupby('event'):
        print(event,'positive',int(g.outcome_r.gt(0).sum()),'/',len(g),'median r',g.outcome_r.median())


def plot(cfg,output,trials,z,frames,choice,reward):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,Normalize
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter
    series=frames['population_time_series'];model=frames['cross_validated_models']
    fig=plt.figure(figsize=(18,13))
    grid=fig.add_gridspec(6,1,height_ratios=[.10,.10,1.35,1,1,.85],
                          left=.075,right=.94,bottom=.075,top=.88,hspace=.25)
    x=trials.pooled_trial.to_numpy();extent=[x.min()-.5,x.max()+.5]
    for row,values,colors,label in [(0,choice,['#7b3294','#269e9e'],'Choice'),
                                     (1,reward,['#e69f00','#169e53'],'Outcome')]:
        ax=fig.add_subplot(grid[row]);ax.imshow((values>0)[None],aspect='auto',interpolation='nearest',
             cmap=ListedColormap(colors),vmin=0,vmax=1,extent=[*extent,0,1]);ax.set(xticks=[],yticks=[])
        ax.set_ylabel(label,rotation=0,ha='right',va='center',fontsize=10);ax.spines[:].set_visible(False)
    heat=fig.add_subplot(grid[2]);cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#ccc')
    im=heat.imshow(z[len(z)//2:,:,1],aspect='auto',interpolation='nearest',origin='upper',cmap=cmap,
                   norm=Normalize(-.5,.5),extent=[*extent,len(z)+.5,len(z)//2+.5])
    heat.set(ylabel='Original neuron rank',yticks=[160,200,250,318],xticks=[])
    heat.set_title('Bout offset · lower half of the original heatmap',fontsize=13)
    cax=heat.inset_axes([1.015,0,.012,1]);bar=fig.colorbar(im,cax=cax);bar.set_label('Peak latency (s)')
    for row,event,predictor,color in [(3,'offset','outcome','#d55e00'),(4,'onset','choice','#0072b2')]:
        ax=fig.add_subplot(grid[row]);part=series[series.group.eq('lower_half')&series.event.eq(event)]
        result=model[model.group.eq('lower_half')&model.event.eq(event)&model.model.eq(predictor)].iloc[0]
        ax.plot(x,part.series_s*1000,color=color,lw=1.2,label=f'Observed {event} mean ({result.units} units)')
        ax.plot(x,part[f'{predictor}_prediction_s']*1000,color='#222',lw=1.3,alpha=.8,
                label=f'Held-out {predictor}-only prediction · R²={result.r2:.1%}')
        ax.axhline(0,color='#888',lw=.7);ax.set(ylabel='Mean peak latency (ms)',xlim=extent,xticks=[])
        ax.legend(loc='upper left',fontsize=9,frameon=False,ncol=2)
        ax.spines[['top','right']].set_visible(False)
    ax=fig.add_subplot(grid[5]);part=series[series.group.eq('lower_half')&series.event.eq('offset')]
    ax.plot(x,part.fraction_reward,color='#169e53',lw=1.5,label='Fraction rewarded')
    ax.plot(x,part.fraction_right,color='#7b3294',lw=1,alpha=.7,label='Fraction right choice')
    ax.set(xlim=extent,ylim=(-.05,1.05),ylabel='Five-trial composition',xlabel='Pooled trial (chronological)')
    ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=10);ax.spines[['top','right']].set_visible(False)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in [('#7b3294','Left'),('#269e9e','Right'),
               ('#e69f00','Omission'),('#169e53','Reward')]],loc='upper center',bbox_to_anchor=(.5,.947),ncol=4,frameon=False)
    fig.suptitle('December 10 · Do shared peak-timing bands follow trial type?',fontsize=20,y=.987)
    fig.text(.5,.958,'Five-trial averages across all trial types · Same original neuron order',ha='center',fontsize=11)
    fig.savefig(output/'bands_and_task_sequence.png',dpi=int(cfg.dpi),facecolor='white');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True)
    names=['choice','outcome','choice_outcome','choice_outcome_interaction']
    labels=['Choice','Outcome','Choice +\noutcome','Choice + outcome\n+ interaction']
    for ax,group,title in zip(axes,['lower_half','all_neurons'],['Lower half of heatmap','Full population']):
        for e,event in enumerate(['onset','offset']):
            data=model[model.group.eq(group)&model.event.eq(event)].set_index('model').loc[names]
            ax.bar(np.arange(4)+(e-.5)*.36,data.r2,width=.36,color=['#0072b2','#d55e00'][e],label=event.title())
        ax.set(xticks=np.arange(4),xticklabels=labels,title=title)
        ax.axhline(0,color='#555',lw=.8);ax.spines[['top','right']].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False)
    axes[0].set_ylabel('Held-out variance explained in population-mean timing (R²)')
    fig.suptitle('Reward/omission predicts offset bands; choice is more informative for onset',fontsize=15)
    fig.text(.5,.025,'Five contiguous test blocks with overlapping windows excluded · Neurons require ≥80% defined peaks',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.06,1,.92]);fig.savefig(output/'task_model_comparison.png',dpi=int(cfg.dpi),facecolor='white');plt.close(fig)
