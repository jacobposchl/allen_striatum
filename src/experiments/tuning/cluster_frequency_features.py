"""Causal trial features and training-only population clustering for decoding."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

from src.data.recording import Recording
from src.data.task import audit_trials
from .bout_event_peak_timing import peak_timing
from .peak_timing_transitions import peak_states, transition_codes, sequence_distance
from .recent_reward_history import preceding_histories


def prepare(cfg):
    root=Path(cfg.source)
    original=OmegaConf.load(root/'config.yaml')
    frame=pd.read_csv(root/'trials.csv')
    bouts=pd.read_csv(root/'included_bouts.csv')
    with np.load(root/'cache/peak_timing.npz') as cache:
        ids=cache['unit_ids'];events=cache['event_types'].tolist()
        latency,_=peak_timing(cache['trial_rate_hz'],cache['offsets_s'])
    states=peak_states(latency.transpose(1,0,2))
    with Recording(original.recording) as recording:
        audited,_=audit_trials(recording)
    if not np.array_equal(audited.index,np.arange(len(audited))):
        raise ValueError('Expected canonical sequential trial rows.')
    current=audited.loc[frame.trial_index]
    following=audited.reindex(frame.trial_index.to_numpy()+1)
    np.testing.assert_array_equal(frame.condition.to_numpy(),
        np.where(current.animal_response.eq(0),'left','right')+np.where(current.rewarded.eq(1),'_reward','_omission'))
    histories=preceding_histories(audited,[int(cfg.history_trials)])
    frame['reward_history']=frame.trial_index.map(histories[f'previous_{cfg.history_trials}_reward_fraction'])
    frame['history_first_trial']=frame.trial_index.map(pd.Series(histories.index,index=histories.index).shift(cfg.history_trials))
    frame['current_choice']=current.animal_response.to_numpy()
    frame['current_reward']=current.rewarded.to_numpy()
    frame['choice_x_reward']=frame.current_choice*frame.current_reward
    frame['probability_left']=current.reward_probabilityL.to_numpy()
    frame['probability_right']=current.reward_probabilityR.to_numpy()
    frame['recording_minute']=current.goCue_start_time.to_numpy()/60
    behavior=bouts.groupby('trial_index').agg(bout_duration_s=('duration_s','mean'),
        bout_count=('duration_s','size'),first_bout_s=('onset_s','min'),last_bout_offset_s=('offset_s','max'))
    frame=frame.merge(behavior,left_on='trial_index',right_index=True,how='left',validate='one_to_one')
    context=['current_choice','current_reward','choice_x_reward','probability_left','probability_right',
             'recording_minute','bout_duration_s','bout_count']
    choice=audited.animal_response.where(audited.usable & audited.animal_response.isin([0,1]))
    reward=audited.rewarded.where(audited.usable & audited.animal_response.isin([0,1]))
    choice_fields=context.copy()
    for lag in range(1,5):
        for name,series in [('choice',choice),('reward',reward)]:
            field=f'{name}_lag{lag}'
            frame[field]=frame.trial_index.map(series.shift(lag))
            choice_fields.append(field)
    margin=np.ceil(4*float(original.smooth_sigma_s)/float(original.bin_size_s))*float(original.bin_size_s)
    frame['feature_available_s']=frame.last_bout_offset_s+float(original.response_stop_s)+margin
    frame['feature_start_s']=frame.first_bout_s+float(original.response_start_s)-margin
    frame['next_cue_s']=following.goCue_start_time.to_numpy()
    frame['next_trial_index']=frame.trial_index+1
    frame['next_right']=following.animal_response.to_numpy()
    frame['next_usable']=following.usable.eq(True).to_numpy()
    frame['adjacent_stored_ids']=(following.stored_trial_index.to_numpy()==current.stored_trial_index.to_numpy()+1)
    frame['feature_before_next_cue']=frame.feature_available_s<frame.next_cue_s
    frame['outcome_before_next_cue']=current.outcome_time.to_numpy()<frame.next_cue_s
    frame['current_usable']=current.usable.to_numpy()
    frame['timing_eligible']=frame.current_usable & frame.feature_before_next_cue & frame.outcome_before_next_cue
    frame['next_choice_eligible']=(frame.timing_eligible & frame.next_usable & frame.adjacent_stored_ids & frame.next_right.isin([0,1]))
    frame['reward_history_eligible']=frame.timing_eligible & frame.reward_history.notna()
    # Purge against the earliest constituent trial of any decoder input or history target.
    first=np.minimum(np.maximum(frame.trial_index.to_numpy()-4,0),
                     frame.history_first_trial.fillna(frame.trial_index).to_numpy())
    frame['feature_first_trial']=first.astype(int)
    frame['footprint_start_s']=np.minimum(audited.goCue_start_time.reindex(first.astype(int)).to_numpy(),frame.feature_start_s)
    adjacent=np.diff(frame.trial_index)==1
    previous_valid=np.r_[False,adjacent & frame.timing_eligible.to_numpy()[:-1]]
    frame['delta_available']=previous_valid
    assert frame.trial_index.is_monotonic_increasing
    assert (frame.loc[frame.timing_eligible,'feature_available_s']<frame.loc[frame.timing_eligible,'next_cue_s']).all()
    return frame,states,ids,events,{'reward_history':context,'next_choice':choice_fields}


def fit_clusters(states,trial_ids,train,cfg):
    positions=np.flatnonzero(train)
    local=states[:,positions]
    adjacent=np.diff(np.asarray(trial_ids)[positions])==1
    codes=transition_codes(local,adjacent)
    if adjacent.sum()<50:
        raise ValueError('Insufficient chronological training transitions.')
    coverage=(codes>=0).sum(axis=1)/adjacent.sum()
    selected=np.flatnonzero((coverage>=cfg.minimum_transition_coverage).all(axis=1))
    minimum_overlap=max(10,int(np.ceil(cfg.minimum_overlap_fraction*adjacent.sum())))
    distance,support=sequence_distance(codes[selected],minimum_overlap)
    if len(selected)<cfg.clusters*5:
        raise ValueError('Insufficient training-supported neurons.')
    tree=linkage(squareform(distance),method='complete')
    labels=cut_tree(tree,n_clusters=cfg.clusters).ravel()
    # Number by training-only mean onset phase; labels are fold-specific groups.
    means=[]
    for group in range(cfg.clusters):
        values=local[selected[labels==group],:,0]
        means.append(np.where(values>=0,values,np.nan).mean() if (values>=0).all()
                     else np.nanmean(np.where(values>=0,values,np.nan)))
    mapping={old:new for new,old in enumerate(np.argsort(means),start=1)}
    labels=np.array([mapping[label] for label in labels])
    info=dict(supported_neurons=len(selected),training_pairs=int(adjacent.sum()),
              silhouette=silhouette_score(distance,labels,metric='precomputed'),minimum_pair_overlap=minimum_overlap,
              insufficient_overlap_pairs=int((support[:,np.triu_indices(len(selected),1)[0],np.triu_indices(len(selected),1)[1]]<minimum_overlap).sum()))
    return selected,labels,coverage,info


def cluster_features(states,selected,labels,events,delta_available):
    data={};coverage_fields=[]
    for group in sorted(np.unique(labels)):
        values=states[selected[labels==group]]
        for e,event in enumerate(events):
            for state,name in [(0,'before'),(1,'near'),(2,'after'),(-1,'undefined')]:
                field=f'cluster{group}_{event}_{name}'
                data[field]=(values[...,e]==state).mean(axis=0)
                if state==-1:coverage_fields.append(field)
            fields=[f'cluster{group}_{event}_{name}' for name in ['before','near','after','undefined']]
            np.testing.assert_allclose(np.stack([data[field] for field in fields]).sum(axis=0),1)
    frame=pd.DataFrame(data)
    frequency_fields=list(frame)
    for field in frequency_fields:
        frame['delta_'+field]=frame[field].diff().where(np.asarray(delta_available))
    return frame,frequency_fields,coverage_fields,['delta_'+field for field in frequency_fields]
