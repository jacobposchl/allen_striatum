"""Inspect realized counts and expected rates on individual held-out trials."""
import numpy as np
import pandas as pd
from scipy import sparse

from src.common.plotting import STYLE
from src.experiments.tuning.trial_event_prediction import prediction_scores


def run(comparison):
    source = comparison.parent
    model = comparison/'basis31'
    out = model/'individual_trial_examples'
    out.mkdir(exist_ok=True)
    examples = pd.read_csv(comparison/'individual_predictions/selected_units.csv')
    units = pd.read_csv(source/'units.csv')
    unit_rows = [int(np.flatnonzero(units.global_unit_id.eq(uid))[0]) for uid in examples.global_unit_id]
    trials = pd.read_csv(source/'choice_trials.csv').set_index('id')
    included = pd.read_csv(model/'trial_window_evaluation/included_trials.csv')
    reference = pd.read_csv(model/'trial_window_evaluation/individual_trial_scores.csv')
    reference = reference.loc[reference.window_ms.eq(100)]
    counts = np.load(source/'fine_counts.npy',mmap_mode='r')[unit_rows]
    with np.load(source/'design.npz') as saved:
        edges,valid,folds = [saved[k] for k in ['edges_s','valid','cv_fold_for_bin']]
    design = sparse.load_npz(model/'cache/task_speed_time.npz')
    coefficients=[]
    for fold in range(3):
        with np.load(model/'fits'/f'task_speed_time_fold{fold}.npz') as saved:
            coefficients.append(saved['coefficients'][unit_rows])
    observed,predicted=[],[]
    for trial in included.itertuples(index=False):
        target=trial.event_s+np.linspace(-1,2,31)
        right=np.clip(np.searchsorted(edges,target),0,len(edges)-1)
        left=np.maximum(right-1,0)
        indices=np.where(abs(edges[left]-target)<abs(edges[right]-target),left,right)
        np.testing.assert_allclose(edges[indices],target,atol=1e-8,rtol=0)
        selected=np.arange(indices[0],indices[-1])
        assert valid[selected].all() and np.all(folds[selected]==trial.fold)
        starts=indices[:-1]-indices[0]
        widths=np.diff(edges)[selected]
        np.testing.assert_allclose(np.add.reduceat(widths,starts),.1,atol=1e-8)
        observed.append(np.add.reduceat(counts[:,selected].T.astype(float),starts,axis=0))
        mu=np.exp(design[selected] @ coefficients[trial.fold].T)*widths[:,None]
        predicted.append(np.add.reduceat(mu,starts,axis=0))
    observed,predicted=np.stack(observed),np.stack(predicted)
    summaries,selections,series=[],[],[]
    for i,unit in enumerate(examples.itertuples(index=False)):
        y,mu=observed[:,:,i],predicted[:,:,i]
        scores=np.array([prediction_scores(a,b) for a,b in zip(y,mu)])
        saved=reference.loc[reference.global_unit_id.eq(unit.global_unit_id)].set_index('trial_id').loc[included.trial_id]
        np.testing.assert_allclose(scores,saved[['pearson_r','r_squared']],atol=1e-9,equal_nan=True)
        finite=np.flatnonzero(np.isfinite(scores[:,1]))
        order=finite[np.argsort(scores[finite,1],kind='stable')]
        selected=[int(order[round(q*(len(order)-1))]) for q in [.1,.5,.9]]
        zero=np.flatnonzero(y.sum(axis=1)==0)
        selected.append(int(zero[len(zero)//2]) if len(zero) else int(order[-1]))
        error=y-mu
        mean_profile_fraction=np.sum(error.mean(axis=0)**2)*len(y)/np.sum(error**2)
        summaries.append(dict(unit_id=unit.id,n_trials=len(y),zero_spike_trials=len(zero),
            median_spikes_per_trial=np.median(y.sum(axis=1)),mean_spikes_per_trial=y.sum(axis=1).mean(),
            mean_predicted_spikes_per_trial=mu.sum(axis=1).mean(),
            mean_profile_fraction_of_squared_error=mean_profile_fraction,
            spike_bin_fraction_of_squared_error=np.sum(error[y>0]**2)/np.sum(error**2)))
        for column,t in enumerate(selected):
            trial=included.iloc[t]
            label=['Poor (10th percentile)','Typical (50th percentile)','Better (90th percentile)','No spikes in window' if len(zero) else 'Best scored trial'][column]
            selections.append(dict(unit_id=unit.id,region=unit.brain_region,label=unit.label,column=column,
                selection=label,trial_id=int(trial.trial_id),time_min=trial.event_s/60,
                condition=int(trial.condition),fold=int(trial.fold),pearson_r=scores[t,0],r_squared=scores[t,1],
                observed_spikes=y[t].sum(),predicted_spikes=mu[t].sum(),
                cue_from_choice_s=trials.loc[trial.trial_id,'goCue_start_time']-trial.event_s))
            for k in range(30):
                series.append(dict(unit_id=unit.id,column=column,time_from_choice_s=-.95+.1*k,
                    observed_hz=y[t,k]*10,predicted_hz=mu[t,k]*10))
    selections,series,summaries=map(pd.DataFrame,[selections,series,summaries])
    selections.to_csv(out/'selected_trials.csv',index=False)
    series.to_csv(out/'selected_trial_rates.csv',index=False)
    summaries.to_csv(out/'neuron_diagnostics.csv',index=False)
    plot(selections,series,out)
    print(selections.to_string(index=False))
    print(summaries.to_string(index=False))


def plot(selections,series,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    conditions=['Left rewarded','Left unrewarded','Right rewarded','Right unrewarded']
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(3,4,figsize=(18,11),sharex=True,sharey='row')
        for row,uid in enumerate(selections.unit_id.unique()):
            for entry in selections.loc[selections.unit_id.eq(uid)].itertuples(index=False):
                ax=axes[row,entry.column]
                part=series.loc[series.unit_id.eq(uid)&series.column.eq(entry.column)]
                ax.bar(part.time_from_choice_s,part.observed_hz,width=.095,color='#94a3b8',alpha=.85)
                ax.stairs(part.predicted_hz,np.linspace(-1,2,31),color='#059669',lw=2)
                ax.axvline(0,color='#334155',ls=':',lw=1)
                ax.axvline(entry.cue_from_choice_s,color='#d97706',ls='--',lw=1)
                score=f'r = {entry.pearson_r:.2f}, R² = {entry.r_squared:.3f}' if np.isfinite(entry.r_squared) else 'r and R² undefined (all zero)'
                ax.set_title(f'{entry.selection}\nTrial ID {entry.trial_id} · {entry.time_min:.1f} min · {conditions[entry.condition]}\n{score}',fontsize=10)
                ax.text(.97,.95,f'Spikes: {entry.observed_spikes:.0f} observed\n{entry.predicted_spikes:.2f} expected',transform=ax.transAxes,ha='right',va='top',fontsize=9,
                    bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
                ax.set(xlim=(-1,2),ylim=(0,None),xlabel='Time from choice (s)')
                if entry.column==0: ax.set_ylabel(f'Unit {uid} · {entry.region} · {entry.label}\nFiring rate (Hz)')
                ax.grid(axis='y',alpha=.15)
            row_values=series.loc[series.unit_id.eq(uid),['observed_hz','predicted_hz']]
            axes[row,0].set_ylim(0,float(row_values.to_numpy().max())*1.25)
        fig.suptitle('December 10 · actual versus predicted individual trials · 31 bases · 100 ms',fontsize=17,y=.99)
        fig.legend([Line2D([],[],color='#94a3b8',lw=6),Line2D([],[],color='#059669',lw=2),Line2D([],[],color='#d97706',ls='--'),Line2D([],[],color='#334155',ls=':')],
            ['Observed counts / 0.1 s','Held-out expected rate','Cue','Choice'],loc='upper center',bbox_to_anchor=(.5,.955),ncol=4,frameon=False)
        fig.text(.065,.025,'First three columns: trials nearest the 10th, 50th and 90th percentiles of finite within-trial R² for each neuron.\nLast column: chronologically middle zero-spike trial. Shared y-axis within each neuron. One spike in a 100-ms bin = 10 Hz. No refitting or smoothing.',fontsize=10)
        fig.subplots_adjust(left=.065,right=.99,top=.84,bottom=.12,hspace=.7,wspace=.15)
        fig.savefig(out/'individual_trials_100ms.png',dpi=180)
        plt.close(fig)
