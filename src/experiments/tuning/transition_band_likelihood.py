"""Test population timing bands against independent sequence and transition references."""
from pathlib import Path
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from .bout_event_peak_timing import peak_timing
from .peak_timing_transitions import peak_states, CONDITIONS


FEATURES = ['Before', 'Near', 'After', 'Before→Near', 'Before→After',
            'Near→Before', 'Near→After', 'After→Before', 'After→Near']
CHANGES = [(0,1),(0,2),(1,0),(1,2),(2,0),(2,1)]


def band_statistics(states, adjacent):
    """Counts and denominators for state bands and six directed state changes."""
    valid = states >= 0
    previous = np.full_like(states,-1)
    previous[:,1:] = states[:,:-1]
    pair = valid & (previous>=0)
    pair[:,0] = False
    pair[:,1:] &= adjacent[None,:,None]
    counts = np.stack([(states == s).sum(axis=0) for s in range(3)] +
                      [((previous==a)&(states==b)&pair).sum(axis=0) for a,b in CHANGES],axis=-1)
    denominator = np.stack([valid.sum(axis=0)]*3 + [pair.sum(axis=0)]*6,axis=-1)
    fractions = np.divide(counts,denominator,out=np.full(counts.shape,np.nan),where=denominator>0)
    return counts,denominator,fractions,previous,pair


def conditional_probabilities(states, previous, adjacent, conditions, prior_strength=10):
    """Leave-one-target-out transition probabilities, with and without task context."""
    n,t,e = states.shape
    context = np.where(previous>=0,previous,3).copy()
    context[:,0] = 3
    context[:,1:][:,~adjacent,:] = 3
    valid = states>=0
    rows = np.broadcast_to(np.arange(n)[:,None],(n,t))
    outputs=[]
    for conditioned in [False,True]:
        probability = np.zeros((n,t,e,3))
        for event in range(e):
            s=states[...,event]; p=context[...,event]; mask=valid[...,event]
            counts=np.zeros((n,4,3))
            np.add.at(counts,(rows[mask],p[mask],s[mask]),1)
            global_counts=counts[rows,p].copy()
            onehot=(s[...,None]==np.arange(3)).astype(float)
            global_counts-=onehot
            pooled=(global_counts+1)/(global_counts.sum(axis=-1,keepdims=True)+3)
            if conditioned:
                key=p+conditions[None,:]*4
                task_counts=np.zeros((n,16,3))
                np.add.at(task_counts,(rows[mask],key[mask],s[mask]),1)
                local=task_counts[rows,key]-onehot
                probability[...,event,:]=(local+prior_strength*pooled)/(local.sum(axis=-1,keepdims=True)+prior_strength)
            else:
                probability[...,event,:]=pooled
        np.testing.assert_allclose(probability.sum(axis=-1),1)
        outputs.append(probability)
    return outputs


def poisson_binomial(probabilities, observed):
    """Exact upper tails and predictive quantiles for independent, unequal Bernoulli trials."""
    n,m=probabilities.shape
    distribution=np.zeros((m,n+1)); distribution[:,0]=1
    for i,p in enumerate(probabilities):
        distribution[:,1:i+2]=(distribution[:,1:i+2]*(1-p[:,None])+
                               distribution[:,:i+1]*p[:,None])
        distribution[:,0]*=1-p
    np.testing.assert_allclose(distribution.sum(axis=1),1,atol=1e-10)
    tail=np.flip(np.cumsum(np.flip(distribution,axis=1),axis=1),axis=1)
    pvalue=tail[np.arange(m),observed.astype(int)]
    quantile=(np.cumsum(distribution,axis=1)>=.95).argmax(axis=1)
    return np.clip(pvalue,0,1),quantile


def run(config_path):
    from .transition_band_likelihood_plot import plot
    cfg=OmegaConf.load(config_path)
    source,output=Path(cfg.source),Path(cfg.output)
    output.mkdir(parents=True,exist_ok=True)
    trials=pd.read_csv(source/'trials.csv')
    assignments=pd.read_csv(source/'transition_sequences/neuron_clusters.csv').set_index('id')
    with np.load(source/'cache/peak_timing.npz') as cache:
        ids=cache['unit_ids']; events=cache['event_types'].tolist()
        latency,boundary=peak_timing(cache['trial_rate_hz'],cache['offsets_s'])
    selected=assignments.loc[ids,'cluster'].to_numpy()>0
    states=peak_states(latency[:,selected].transpose(1,0,2))
    n,t,e=states.shape
    adjacent=np.diff(trials.trial_index.to_numpy())==1
    observed,denominator,fraction,previous,pair=band_statistics(states,adjacent)
    tested=denominator>=cfg.minimum_neurons
    assert tested[:,:,:3].all()
    rows=[]
    for trial in range(t):
        for event in range(e):
            for feature in range(len(FEATURES)):
                if not tested[trial,event,feature]:continue
                rows.append(dict(position=trial,event=events[event],feature=FEATURES[feature],
                                 trial_index=int(trials.trial_index.iloc[trial]),
                                 condition=trials.condition.iloc[trial],minute=trials.onset_s.iloc[trial]/60,
                                 count=int(observed[trial,event,feature]),defined_neurons=int(denominator[trial,event,feature]),
                                 observed_fraction=fraction[trial,event,feature]))
    table=pd.DataFrame(rows)
    number_tests=int(tested.sum())
    print(f'{n} neurons; {number_tests} state/transition tests across both events.',flush=True)
    probabilities=conditional_probabilities(states,previous,adjacent,
                    np.array([CONDITIONS.index(c) for c in trials.condition]),cfg.task_prior_strength)
    for name,prediction in zip(['transition','task_transition'],probabilities):
        probs=np.stack([prediction[...,s]*(states>=0) for s in range(3)] +
                       [prediction[...,b]*pair*(previous==a) for a,b in CHANGES],axis=-1)
        probabilities_flat=probs[:,tested]
        pvalue,upper=poisson_binomial(probabilities_flat,observed[tested])
        table[name+'_expected_fraction']=probabilities_flat.sum(axis=0)/denominator[tested]
        table[name+'_pointwise_upper95']=upper/denominator[tested]
        table[name+'_p']=pvalue
        table[name+'_p_scan']=np.minimum(pvalue*number_tests,1)
        print(f'{name}: {(table[name+"_p_scan"]<=.05).sum()} scan-adjusted enrichments',flush=True)

    rng=np.random.default_rng(cfg.seed)
    simulated=np.empty((cfg.shuffles,number_tests),dtype=np.float32)
    neurons=np.arange(n)[:,None]
    for repeat in range(cfg.shuffles):
        shifts=rng.integers(0,t,size=(n,1))
        index=(np.arange(t)[None,:]+shifts)%t
        shifted=states[neurons,index]
        _,_,shift_fraction,_,_=band_statistics(shifted,adjacent)
        simulated[repeat]=shift_fraction[tested]
        if (repeat+1)%250==0:print(f'Sequence shuffles {repeat+1}/{cfg.shuffles}',flush=True)
    assert np.isfinite(simulated).all()
    mean,sd=simulated.mean(axis=0),simulated.std(axis=0,ddof=1)
    assert (sd>0).all()
    maxima=((simulated-mean)/sd).max(axis=1)
    z=(table.observed_fraction.to_numpy()-mean)/sd
    table['shift_expected_fraction']=mean
    table['shift_simultaneous_upper95']=mean+np.quantile(maxima,.95)*sd
    table['shift_p_scan']=(1+(maxima[:,None]>=z[None,:]).sum(axis=0))/(1+cfg.shuffles)
    table['shift_z']=z
    table.to_csv(output/'all_band_tests.csv',index=False)
    # A band's behavioral description is independent of the neuron clustering.
    bouts=pd.read_csv(source/'bout_boundary_audit/bout_checks.csv')
    behavior=bouts.groupby('trial_index').agg(mean_bout_duration_s=('duration_s','mean'),
        lick_contacts=('lick_contacts','sum'),bout_count=('duration_s','size'),
        maximum_gap_threshold_shift_s=('offset_change_gap_0.4_s',lambda x:abs(x).max()))
    top=table.nsmallest(12,'task_transition_p_scan').merge(behavior,left_on='trial_index',right_index=True,how='left')
    top.to_csv(output/'strongest_bands.csv',index=False)
    summary=[]
    for event in events:
        for family,features in [('state',FEATURES[:3]),('change',FEATURES[3:])]:
            part=table[(table.event==event)&table.feature.isin(features)]
            row=dict(event=event,family=family,tests=len(part))
            for name in ['shift','transition','task_transition']:
                sig=part[name+'_p_scan']<=.05
                row[name+'_enrichments']=int(sig.sum())
                row[name+'_trials']=int(part.loc[sig,'trial_index'].nunique())
            summary.append(row)
    summary=pd.DataFrame(summary)
    summary.to_csv(output/'reference_summary.csv',index=False)
    condition_summary=table[table.feature.isin(FEATURES[:3])].groupby(['event','feature','condition']).agg(
        observed_fraction=('observed_fraction','mean'),transition_expected=('transition_expected_fraction','mean'),
        task_expected=('task_transition_expected_fraction','mean')).reset_index()
    condition_summary.to_csv(output/'condition_summary.csv',index=False)
    near=table[(table.event=='offset')&(table.feature=='Near')].merge(behavior,left_on='trial_index',right_index=True)
    rho=spearmanr(near.observed_fraction,near.mean_bout_duration_s).statistic
    print(summary.to_string(index=False),flush=True)
    print(top[['trial_index','minute','event','feature','condition','count','defined_neurons','observed_fraction',
               'task_transition_expected_fraction','task_transition_p_scan','shift_p_scan','mean_bout_duration_s']].to_string(index=False),flush=True)
    plot(output,table,trials,top)
    (output/'summary.txt').write_text(summary.to_string(index=False)+'\n\n'+
        top.to_string(index=False)+f'\nOffset-near fraction versus mean bout duration: Spearman rho={rho:.3f}.\n')
    (output/'methods.txt').write_text(
        f'{n} previously supported neurons, no cluster-specific selection; single-trial states with existing '
        '100 ms temporal bins/smoothing, no across-trial averages. Before/near/after thresholds ±100 ms. '
        'Test state concentration and six directed changes at the same original trial; transitions '
        'never cross source-trial gaps. Missing peaks excluded and minimum 50 defined neurons per test. '
        'Transition reference: each neuron has its own conditional next-state distribution given its '
        'observed previous state; reset after a gap or missing previous peak. Estimate with add-one '
        'smoothing, leaving the current target observation out. Task reference additionally conditions '
        f'on the current four-way choice/outcome, shrinking local rows by {cfg.task_prior_strength} '
        'pseudo-observations toward the pooled leave-one-target-out transition distribution. '
        'Condition on the observed current valid-neuron mask; missingness is not simulated or tested. '
        'Assume conditional independence between neurons. Exact Poisson-binomial upper tails for '
        f'each count; Bonferroni across ALL {number_tests} tested trial/event/state/change combinations. '
        'These plug-in, leave-one-target-out model references do not account fully for parameter '
        'uncertainty, rate drift, bout duration, movement, latent task state or sensor artifacts. '
        f'Sequence reference: {cfg.shuffles} independent circular shifts of each neuron, with the same '
        'shift for onset and offset; preserves state/missingness/run patterns cyclically but disrupts '
        'shared trial alignment and task timing. Max-standardized-fraction calibration across all '
        'tested cells gives scan-adjusted empirical reference probabilities. Shifts assume stationary '
        'sequences; cyclic boundary joins and source-trial gaps are limitations. Neither reference '
        'establishes neural interaction or causality. Bands noticed before testing: exploratory '
        'model-based surprise, not a probability that chance is the cause.\n')
    OmegaConf.save(cfg,output/'config.yaml')
