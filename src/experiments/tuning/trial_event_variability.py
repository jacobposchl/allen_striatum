"""Fixed-parameter predictive checks; these are not estimates of a neural noise ceiling."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import false_discovery_control, rankdata

from src.common.plotting import STYLE


def reconstruct(comparison):
    source=comparison.parent
    model=comparison/'basis31'
    units=pd.read_csv(source/'units.csv')
    included=pd.read_csv(model/'trial_window_evaluation/included_trials.csv')
    trials=pd.read_csv(source/'choice_trials.csv').set_index('id').loc[included.trial_id]
    counts=np.load(source/'fine_counts.npy',mmap_mode='r')
    with np.load(source/'design.npz') as d:
        edges,valid,folds=[d[k] for k in ['edges_s','valid','cv_fold_for_bin']]
    design=sparse.load_npz(model/'cache/task_speed_time.npz')
    coefficients=[]
    for fold in range(3):
        with np.load(model/'fits'/f'task_speed_time_fold{fold}.npz') as d:
            coefficients.append(d['coefficients'])
    ys,mus=[],[]
    for t in included.itertuples(index=False):
        target=t.event_s+np.linspace(-1,2,31)
        right=np.clip(np.searchsorted(edges,target),0,len(edges)-1)
        left=np.maximum(right-1,0)
        index=np.where(abs(edges[left]-target)<abs(edges[right]-target),left,right)
        np.testing.assert_allclose(edges[index],target,rtol=0,atol=1e-8)
        selected=np.arange(index[0],index[-1])
        assert valid[selected].all() and np.all(folds[selected]==t.fold)
        widths=np.diff(edges)[selected]
        starts=index[:-1]-index[0]
        y=np.asarray(counts[:,selected],float).T
        mu=np.exp(design[selected]@coefficients[t.fold].T)*widths[:,None]
        ys.append(np.add.reduceat(y,starts,axis=0))
        mus.append(np.add.reduceat(mu,starts,axis=0))
    return units,included,trials,np.stack(ys),np.stack(mus)


def median_block_r2(y,mu,groups):
    """Score 100-ms bins within each original held-out sub-block, then take median."""
    values=[]
    for block in np.unique(groups):
        a=y[...,groups==block,:]
        b=mu[groups==block,:]
        centered=a-a.mean(axis=(-2,-1),keepdims=True)
        denominator=(centered**2).sum(axis=(-2,-1))
        numerator=((a-b)**2).sum(axis=(-2,-1))
        values.append(np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0))
    return 1-np.nanmedian(np.stack(values),axis=0)


def centered_trial_error(y,mu,metadata):
    """Remove mean count errors within sub-block × condition before checking variability."""
    residual=y.sum(axis=1)-mu.sum(axis=1)
    expected=mu.sum(axis=1)
    denominator=np.zeros(y.shape[-1])
    for group in metadata.groupby(['subblock','condition']).indices.values():
        residual[group]-=residual[group].mean(axis=0)
        denominator+=expected[group].sum(axis=0)*(1-1/len(group))
    return (residual**2).sum(axis=0)/denominator


def latency_check(y,mu,metadata,trials,units,rng,out,rank=False):
    """Exploratory association, permuting latency within sub-block × condition."""
    latency=(trials.choice_time-trials.goCue_start_time).to_numpy()
    groups=list(metadata.groupby(['subblock','condition']).indices.values())
    x=latency.copy()
    residuals=np.concatenate([(y[:,a:b]-mu[:,a:b]).sum(axis=1) for a,b in [(0,30),(7,10),(10,13)]],axis=1)
    for group in groups:
        if rank:
            x[group]=rankdata(x[group])
            residuals[group]=rankdata(residuals[group],axis=0)
        x[group]-=x[group].mean()
        residuals[group]-=residuals[group].mean(axis=0)
    denominator=np.sqrt((x*x).sum()*(residuals**2).sum(axis=0))
    observed=np.divide(x@residuals,denominator,out=np.zeros(residuals.shape[1]),where=denominator>0)
    nperm=2000
    permuted=np.tile(x,(nperm,1))
    for group in groups:
        for row in range(nperm):
            permuted[row,group]=rng.permutation(x[group])
    null=permuted@residuals
    null=np.divide(null,denominator[None,:],out=np.zeros_like(null),where=denominator[None,:]>0)
    p=(1+(abs(null)>=abs(observed)[None,:]).sum(axis=0))/(nperm+1)
    q=false_discovery_control(p)
    rows=[]
    for j,window in enumerate(['whole_trial_-1_to_2','prechoice_-0.3_to_0','postchoice_0_to_0.3']):
        for i,unit in units.iterrows():
            k=j*len(units)+i
            rows.append(dict(global_unit_id=unit.global_unit_id,unit_id=unit.id,window=window,
                residual_latency_r=observed[k],permutation_p=p[k],fdr_q=q[k]))
    result=pd.DataFrame(rows)
    result.to_csv(out/('latency_rank_associations.csv' if rank else 'latency_residual_associations.csv'),index=False)
    return result


def run(comparison):
    out=comparison/'basis31/variability_checks'
    out.mkdir(exist_ok=True)
    units,metadata,trials,y,mu=reconstruct(comparison)
    complete=np.isfinite(mu).all(axis=(0,1)) & (y.sum(axis=(0,1))>0)
    excluded=units.loc[~complete,['global_unit_id','id']].copy()
    excluded.to_csv(out/'excluded_units.csv',index=False)
    units=units.loc[complete].reset_index(drop=True)
    y,mu=y[:,:,complete],mu[:,:,complete]
    assert np.all(mu>0)
    # This check conditions on the fitted means. No fit/posterior uncertainty is added.
    rng=np.random.default_rng(20261023)
    nrep=200
    groups=metadata.subblock.to_numpy()
    centered_error=centered_trial_error(y,mu,metadata)
    reference=pd.read_csv(comparison/'basis31/trial_window_evaluation/subblock_scores.csv')
    reference=reference.loc[reference.window_ms.eq(100)&reference.evaluation.eq('individual_trials')]
    rows=[]
    for i,unit in units.iterrows():
        actual,mean=y[:,:,i],mu[:,:,i]
        totals,expected=actual.sum(axis=1),mean.sum(axis=1)
        simulated=rng.poisson(mean,size=(nrep,*mean.shape)).astype(float)
        simulated_totals=simulated.sum(axis=2)
        # Sum-squared residual / sum expected: expectation exactly 1 under independent Poisson.
        bin_error=((actual-mean)**2).sum()/mean.sum()
        trial_error=((totals-expected)**2).sum()/expected.sum()
        null_bin=((simulated-mean)**2).sum(axis=(1,2))/mean.sum()
        null_trial=((simulated_totals-expected)**2).sum(axis=1)/expected.sum()
        null_r2=median_block_r2(simulated,mean,groups)
        actual_r2=float(median_block_r2(actual,mean,groups))
        saved=reference.loc[reference.global_unit_id.eq(unit.global_unit_id)].r_squared.median()
        np.testing.assert_allclose(actual_r2,saved,atol=1e-9)
        zero=(totals==0).mean()
        null_zero=(simulated_totals==0).mean(axis=1)
        row=dict(unit_id=unit.id,global_unit_id=unit.global_unit_id,
            observed_r2=actual_r2,simulated_r2_median=np.nanmedian(null_r2),
            simulated_r2_low=np.nanquantile(null_r2,.025),simulated_r2_high=np.nanquantile(null_r2,.975),
            bin_error_ratio=bin_error,trial_error_ratio=trial_error,
            centered_trial_error_ratio=centered_error[i],
            bin_error_null_low=np.quantile(null_bin,.025),bin_error_null_high=np.quantile(null_bin,.975),
            trial_error_null_low=np.quantile(null_trial,.025),trial_error_null_high=np.quantile(null_trial,.975),
            observed_zero_fraction=zero,expected_zero_fraction=np.exp(-expected).mean(),
            zero_null_low=np.quantile(null_zero,.025),zero_null_high=np.quantile(null_zero,.975),
            observed_total_spikes=totals.sum(),predicted_total_spikes=expected.sum(),
            bin_error_tail=(1+(null_bin>=bin_error).sum())/(nrep+1),
            trial_error_tail=(1+(null_trial>=trial_error).sum())/(nrep+1))
        rows.append(row)
        if (i+1)%60==0: print(f'Predictive checks: {i+1}/{len(units)} neurons',flush=True)
    result=pd.DataFrame(rows)
    result['bin_error_fdr_q']=false_discovery_control(result.bin_error_tail.to_numpy())
    result['trial_error_fdr_q']=false_discovery_control(result.trial_error_tail.to_numpy())
    result.to_csv(out/'poisson_predictive_checks.csv',index=False)
    associations=latency_check(y,mu,metadata,trials,units,rng,out)
    ranked=latency_check(y,mu,metadata,trials,units,np.random.default_rng(20261024),out,rank=True)
    sensitivity=associations.merge(ranked,on=['global_unit_id','unit_id','window'],suffixes=('_linear','_rank'))
    sensitivity.to_csv(out/'latency_sensitivity.csv',index=False)
    plot(result,associations,out)
    print(f'Complete neurons: {len(units)}; excluded: {len(excluded)}',flush=True)
    print(result[['bin_error_ratio','trial_error_ratio','observed_r2','simulated_r2_median']].median().to_string())
    print('Above 95% null interval (bin / trial errors / zero trials):',
        int((result.bin_error_ratio>result.bin_error_null_high).sum()),
        int((result.trial_error_ratio>result.trial_error_null_high).sum()),
        int((result.observed_zero_fraction>result.zero_null_high).sum()))
    print('Conditional simulation flags at FDR .05 (bin / trial):',
        int(result.bin_error_fdr_q.lt(.05).sum()),int(result.trial_error_fdr_q.lt(.05).sum()))
    print('Latency associations FDR .05:',int(associations.fdr_q.lt(.05).sum()),'tests;',
        associations.loc[associations.fdr_q.lt(.05),'unit_id'].nunique(),'neurons')
    print(result.loc[result.unit_id.isin([339,321,442])].to_string(index=False))
    print(associations.sort_values('fdr_q').head(8).to_string(index=False))


def plot(result,associations,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(2,2,figsize=(12,9))
        ax=axes[0,0]
        ax.scatter(result.simulated_r2_median,result.observed_r2,s=12,alpha=.55,color='#2563eb')
        limits=[min(result.observed_r2.min(),result.simulated_r2_median.min())-.02,
                max(result.observed_r2.max(),result.simulated_r2_median.max())+.02]
        ax.plot(limits,limits,'--',color='#64748b')
        ax.set(xlabel='R² on simulated Poisson spikes',ylabel='R² on actual spikes',title='Same predictions; simulated versus actual data',xlim=limits,ylim=limits)
        ax=axes[0,1]
        ax.scatter(result.bin_error_ratio,result.trial_error_ratio,s=12,alpha=.55,color='#2563eb')
        ax.axhline(1,color='#64748b',ls='--');ax.axvline(1,color='#64748b',ls='--')
        ax.set(xscale='log',yscale='log',xlabel='100-ms squared error / Poisson expectation',ylabel='Trial-total squared error / Poisson expectation',title='Error beyond fitted Poisson variability')
        ax=axes[1,0]
        ax.scatter(result.expected_zero_fraction,result.observed_zero_fraction,s=12,alpha=.55,color='#2563eb')
        ax.plot([0,1],[0,1],'--',color='#64748b')
        ax.set(xlabel='Expected fraction of zero-spike trials',ylabel='Observed fraction',title='Does the model predict the silent trials?',xlim=(0,1),ylim=(0,1))
        ax=axes[1,1]
        for window,color in zip(associations.window.unique(),['#64748b','#d97706','#059669']):
            part=associations.loc[associations.window.eq(window)]
            ax.scatter(part.residual_latency_r,-np.log10(part.fdr_q),s=10,alpha=.5,color=color,label=window.replace('_',' '))
        ax.axhline(-np.log10(.05),color='#64748b',ls='--')
        ax.set(xlabel='Residual association with cue-to-lick delay',ylabel='−log10(FDR q)',title='Exploratory timing association')
        ax.legend(fontsize=8,frameon=False)
        fig.suptitle('December 10 · 31-basis model · trial variability checks',fontsize=16)
        fig.text(.08,.025,'Fixed held-out rates; 200 Poisson replicates per neuron. R²: median across the original held-out sub-blocks.\nLatency: 2,000 permutations within sub-block × choice/outcome condition; FDR across all tested neurons/windows.\nConditional model checks, not a noise ceiling: parameter uncertainty and unmodeled spike dependence are not simulated.',fontsize=9)
        fig.subplots_adjust(left=.08,right=.98,top=.91,bottom=.16,wspace=.3,hspace=.4)
        fig.savefig(out/'variability_checks.png',dpi=180)
        plt.close(fig)
