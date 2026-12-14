"""Population timing-state changes and leave-one-neuron-out transition associations."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from .peak_timing_transitions import transition_codes, CONDITIONS


def categorical_agreement(values, categories, minimum_overlap):
    """Cohen-style chance-corrected agreement on pairwise jointly observed positions."""
    valid = (values >= 0).astype(float)
    overlap = valid @ valid.T
    matches = np.zeros_like(overlap)
    expected_counts = np.zeros_like(overlap)
    for category in range(categories):
        indicator = (values == category).astype(float)
        matches += indicator @ indicator.T
        counts = indicator @ valid.T
        expected_counts += counts * counts.T
    observed = np.divide(matches, overlap, out=np.full_like(overlap,np.nan), where=overlap>0)
    expected = np.divide(expected_counts, overlap**2, out=np.full_like(overlap,np.nan), where=overlap>0)
    agreement = np.divide(observed-expected, 1-expected, out=np.full_like(overlap,np.nan), where=(1-expected)>1e-12)
    agreement[overlap < minimum_overlap] = np.nan
    np.testing.assert_allclose(agreement,agreement.T,equal_nan=True)
    return agreement, overlap


def vector_correlation(x, y):
    """Centered vector correlation over trial pairs and three state-change components."""
    x=x-x.mean(axis=0,keepdims=True)
    y=y-y.mean(axis=0,keepdims=True)
    norm=np.sqrt(np.sum(x*x)*np.sum(y*y))
    return float(np.sum(x*y)/norm) if norm>1e-12 else np.nan


def neuron_population_association(states, adjacent, pair_types, reference_members, minimum_pairs):
    indicator=np.stack([states==k for k in range(3)],axis=-1).astype(float)
    valid=(states[:,:-1]>=0)&(states[:,1:]>=0)&adjacent[None,:]
    changes=indicator[:,1:]-indicator[:,:-1]
    reference_valid=valid & reference_members[:,None]
    counts=reference_valid.sum(axis=0)
    totals=(changes*reference_valid[...,None]).sum(axis=0)
    rows=[]
    for u in range(len(states)):
        own=reference_valid[u].astype(int)
        other_counts=counts-own
        population=np.divide(totals-changes[u]*own[:,None],other_counts[:,None],
                             out=np.full_like(totals,np.nan),where=other_counts[:,None]>0)
        keep=valid[u] & (other_counts>=20)
        n=int(keep.sum())
        row=dict(unit_row=u,valid_pairs=n,raw_r=np.nan,condition_adjusted_r=np.nan)
        if n>=minimum_pairs:
            x,y=changes[u,keep].copy(),population[keep].copy()
            row['raw_r']=vector_correlation(x,y)
            types=pair_types[keep]
            for group in np.unique(types):
                chosen=types==group
                x[chosen]-=x[chosen].mean(axis=0,keepdims=True)
                y[chosen]-=y[chosen].mean(axis=0,keepdims=True)
            row['condition_adjusted_r']=vector_correlation(x,y)
        rows.append(row)
    return pd.DataFrame(rows), totals, counts, valid


def run(config_path):
    from .population_timing_transition_plot import plot_population, plot_association, plot_similarities
    cfg=OmegaConf.load(config_path)
    source,output=Path(cfg.source),Path(cfg.output)
    output.mkdir(parents=True,exist_ok=True)
    trials=pd.read_csv(source/'trial_key.csv')
    units=pd.read_csv(source/'neuron_clusters.csv').set_index('id')
    events=['onset','offset']
    arrays=[]
    for event in events:
        table=pd.read_csv(source/f'{event}_state_sequences.csv',index_col=0)
        np.testing.assert_array_equal(table.columns.astype(int),trials.trial_index)
        table=table.loc[units.index]
        raw=table.to_numpy()
        if not np.isin(raw,['B','N','A','?']).all():
            raise ValueError('Unknown state labels.')
        arrays.append(np.select([raw=='B',raw=='N',raw=='A'],[0,1,2],default=-1))
    states=np.stack(arrays,axis=-1)
    adjacent=np.diff(trials.trial_index)==1
    condition=np.array([CONDITIONS.index(name) for name in trials.condition])
    pair_types=condition[:-1]*4+condition[1:]
    codes=transition_codes(states,adjacent)
    clustered=units.cluster.to_numpy()>0
    cluster_order=np.flatnonzero(clustered)
    cluster_order=cluster_order[np.argsort(units.display_rank.to_numpy()[cluster_order])]
    population_rows,transition_rows,association_frames=[],[],[]
    occupancy=np.stack([(states==k).mean(axis=0) for k in [0,1,2,-1]],axis=-1)
    np.testing.assert_allclose(occupancy.sum(axis=-1),1)
    changes_by_event=[]
    neuron_similarity=[]
    trial_similarity=[]
    for e,event in enumerate(events):
        association,totals,counts,valid=neuron_population_association(
            states[...,e],adjacent,pair_types,np.ones(len(units),bool),cfg.minimum_association_pairs)
        sensitivity,_,_,_=neuron_population_association(
            states[...,e],adjacent,pair_types,clustered,cfg.minimum_association_pairs)
        association['unit_id']=units.index.to_numpy()
        association['cluster']=units.cluster.to_numpy()
        association['event']=event
        association['clustered_reference_raw_r']=sensitivity.raw_r
        association['clustered_reference_adjusted_r']=sensitivity.condition_adjusted_r
        association_frames.append(association)
        population_change=np.divide(totals,counts[:,None],out=np.full_like(totals,np.nan),where=counts[:,None]>0)
        np.testing.assert_allclose(population_change[adjacent].sum(axis=-1),0,atol=1e-12)
        changes_by_event.append(population_change)
        for t,trial in trials.iterrows():
            population_rows.append(dict(event=event,trial_index=trial.trial_index,condition=trial.condition,
                recording_min=trial.onset_s/60,total_neurons=len(units),
                defined_neurons=int((states[:,t,e]>=0).sum()),
                **{f'{name}_fraction':occupancy[t,e,k] for k,name in enumerate(['before','near','after','undefined'])}))
        for t in np.flatnonzero(adjacent):
            count=np.bincount(codes[:,t,e][codes[:,t,e]>=0],minlength=9)
            assert count.sum()==counts[t]
            row=dict(event=event,from_trial=int(trials.trial_index.iloc[t]),to_trial=int(trials.trial_index.iloc[t+1]),
                     from_condition=trials.condition.iloc[t],to_condition=trials.condition.iloc[t+1],
                     defined_neurons=int(counts[t]))
            row.update({f'delta_{name}_fraction':population_change[t,k] for k,name in enumerate(['before','near','after'])})
            row.update({f'{a}_to_{b}_fraction':count[i*3+j]/counts[t] if counts[t] else np.nan
                        for i,a in enumerate(['before','near','after']) for j,b in enumerate(['before','near','after'])})
            transition_rows.append(row)
        similarity,support=categorical_agreement(codes[cluster_order,:,e],9,cfg.minimum_neuron_overlap)
        np.fill_diagonal(similarity,np.nan)
        neuron_similarity.append(similarity)
        pd.DataFrame(similarity,index=units.index[cluster_order],columns=units.index[cluster_order]).to_csv(output/f'{event}_neuron_transition_similarity.csv',index_label='unit_id')
        similarity,support=categorical_agreement(states[...,e].T,3,cfg.minimum_trial_overlap)
        np.fill_diagonal(similarity,np.nan)
        trial_similarity.append(similarity)
        pd.DataFrame(similarity,index=trials.trial_index,columns=trials.trial_index).to_csv(output/f'{event}_trial_state_similarity.csv',index_label='trial_index')
    population_table=pd.DataFrame(population_rows)
    population_table.to_csv(output/'population_state_fractions.csv',index=False)
    pd.DataFrame(transition_rows).to_csv(output/'population_transition_fractions.csv',index=False)
    associations=pd.concat(association_frames,ignore_index=True)
    associations.to_csv(output/'neuron_population_associations.csv',index=False)
    summary=associations.groupby(['event','cluster']).agg(neurons=('unit_id','size'),
        evaluated=('raw_r','count'),median_raw_r=('raw_r','median'),median_adjusted_r=('condition_adjusted_r','median'))
    summary.to_csv(output/'association_summary.csv')
    all_summary=associations.groupby('event')[['raw_r','condition_adjusted_r','clustered_reference_raw_r','clustered_reference_adjusted_r']].median()
    plot_population(output,trials,occupancy,np.stack(changes_by_event,axis=1))
    plot_association(output,associations)
    plot_similarities(output,trials,units.iloc[cluster_order],neuron_similarity,trial_similarity)
    report=(f'Population reference: all {len(units)} neurons. Missing states shown separately; no across-trial averaging.\n'
            f'{adjacent.sum()} truly consecutive pairs; {sum(~adjacent)} trial gaps excluded.\n'
            'Association uses signed changes in three one-hot state indicators and the mean change of other neurons '
            'defined on both trials. The tested neuron is excluded from the reference. Current/next trial '
            'choice-outcome adjustment removes means within 16 transition types before calculating vector correlation.\n'
            +summary.round(4).to_string()+'\n\nOverall medians and clustered-reference sensitivity:\n'+all_summary.round(4).to_string()+'\n'
            'Descriptive associations only; no significance or causal claims. Shared behavior, recording time, '
            'timing-estimation error and other covariates can remain after condition adjustment.\n')
    (output/'summary.txt').write_text(report)
    (output/'methods.txt').write_text(
        f'Source {source}; reuse exact individual-trial B/N/A/? sequences and existing groups. '
        'Population fractions use all 318 neurons as a fixed denominator, with undefined explicitly shown. '
        'Population changes instead use the same finite-at-both-times cohort on each consecutive trial pair; '
        'this avoids apparent changes due solely to changing availability. Such changes need not equal '
        'differences between the fixed-denominator occupancy traces. One-hot change is e_next-e_current; '
        'population change is the mean one-hot change. Individual association is centered vector correlation '
        'over pairs and three state components; no arbitrary numeric ordering is needed. Exclude target neuron '
        'from reference and require at least 20 other observed neurons per pair. '
        f'Require {cfg.minimum_association_pairs} valid pairs for individual association. '
        'Condition adjustment is within-neuron demeaning within each of the 16 from/to choice-outcome pairs, '
        'applied to both individual and population vectors. No prediction/cross-validation claim. Sensitivity '
        'uses only the 145 clustered neurons as the population reference, again excluding the target. '
        'Neuron matrices compare directed transitions at identical trial pairs in the existing cluster order. '
        'Trial matrices compare each neuron’s state at two trials, using all 318 neurons with pairwise complete '
        'observations. Both use (observed agreement - expected agreement)/(1 - expected agreement), with '
        'expected agreement from marginal category frequencies on the exact common observations. '
        f'Minimum common support: {cfg.minimum_neuron_overlap} pairs for neuron comparisons, '
        f'{cfg.minimum_trial_overlap} neurons for trial comparisons. Undefined and insufficient-support comparisons '
        'and diagonals are masked; zero means marginal-chance agreement, not zero matching states. '
        'Cell-type and anatomical labels are descriptive annotations; groups are exploratory, not validated classes.\n')
    OmegaConf.save(cfg,output/'config.yaml')
    print(report,flush=True)
    print(output,flush=True)
