"""Select persistently high- and low-change neurons and show their trial responses."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.single_unit_bout_evolution import CONDITIONS, bout_end_summary
from src.experiments.tuning.random_bout_response_examples import plot


def select_examples(cache, trials, units, cfg):
    if cfg.get('selection_condition') is not None:
        condition = cfg.selection_condition
        first, last = int(cfg.selection_first_trial), int(cfg.selection_last_trial)
        indices = np.flatnonzero(trials.condition.eq(condition) & trials.condition_trial.between(first,last))
        count = int(cfg.number_of_examples)
        if condition not in CONDITIONS or first > last or len(indices) != last-first+1 or not 1 <= count <= len(units):
            raise ValueError('Invalid local selection interval or example count')
        scores = cache['scaled_rms_change'][indices]
        if not np.isfinite(scores).all():
            raise ValueError('Selected interval must have complete rolling response windows')
        ranked = units.copy()
        ranked['change_score'] = scores.mean(axis=0)
        ranked['mean_rms_change_hz'] = cache['rms_change_hz'][indices].mean(axis=0)
        selected = ranked.sort_values(['change_score','id'],ascending=[False,True]).head(count).copy()
        selected['change_group'] = f'LR trials {first}–{last}'
        return selected,ranked
    scores, active = [], []
    for condition in CONDITIONS:
        indices = np.flatnonzero(trials.condition.eq(condition))
        scores.append(np.nanmedian(cache['scaled_rms_change'][indices],axis=0))
        active.append((np.ptp(cache['baseline_relative_response_hz'][indices],axis=-1)>1e-10).mean(axis=0))
    ranked = units.copy()
    ranked['change_score'] = np.mean(scores,axis=0)
    ranked['minimum_active_fraction'] = np.min(active,axis=0)
    ranked['eligible'] = ranked.minimum_active_fraction >= float(cfg.minimum_active_fraction)
    eligible = ranked.loc[ranked.eligible].sort_values(['change_score','id'])
    count = int(cfg.examples_per_group)
    if count < 1 or len(eligible) < 2*count:
        raise ValueError('Not enough eligible neurons for disjoint example groups')
    low = eligible.head(count).assign(change_group='Low change')
    high = eligible.tail(count).iloc[::-1].assign(change_group='High change')
    return pd.concat([high,low],ignore_index=True),ranked


def run(cfg):
    source,change_source,output = map(resolve,[cfg.source,cfg.change_source,cfg.output])
    settings = OmegaConf.load(change_source/'config.yaml')
    for key in ['recording','source','bin_size_s','baseline_start_s','baseline_stop_s','response_stop_s']:
        if settings[key] != cfg[key]:
            raise ValueError(f'Example settings differ from response-change analysis: {key}')
    trials = pd.read_csv(change_source/'trials.csv')
    units = pd.read_csv(change_source/'neuron_scales.csv')
    rows = pd.read_csv(change_source/'row_order.csv')
    units['row_rank'] = units.id.map(rows.set_index('id').row_rank)
    if cfg.get('selection_condition') is not None:
        panel_rows = pd.read_csv(change_source/'panel_row_order.csv')
        panel_rows = panel_rows.loc[panel_rows.condition.eq(cfg.selection_condition)]
        units['row_rank'] = units.id.map(panel_rows.set_index('unit_id').row_rank)
    with np.load(change_source/'cache/response_change.npz') as cached:
        np.testing.assert_array_equal(cached['unit_ids'],units.id)
        selected,ranked = select_examples(cached,trials,units,cfg)
    output.mkdir(parents=True,exist_ok=True)
    selected.to_csv(output/'selected_units.csv',index=False)
    ranked.to_csv(output/'selection_scores.csv',index=False)
    trials.to_csv(output/'trials.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    dt = float(cfg.bin_size_s)
    edges = np.linspace(cfg.response_start_s,cfg.response_stop_s,
                        round((cfg.response_stop_s-cfg.response_start_s)/dt)+1)
    events = pd.read_csv(source/'psth_bout_events.csv')
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        covered = np.zeros(len(events),dtype=bool)
        for low,high in recording.intervals('behavior')-origin:
            covered |= (events.onset_s+min(edges[0],cfg.baseline_start_s)>=low)&(events.onset_s+edges[-1]<=high)
        events = events.loc[covered]
        lookup = pd.Index(trials.trial_index).get_indexer(events.trial_index)
        if (lookup<0).any():
            raise ValueError('Example events do not match response-change trials')
        np.testing.assert_array_equal(np.bincount(lookup),trials.bouts)
        np.testing.assert_array_equal(trials.condition.iloc[lookup],events.condition)
        rates = np.zeros((len(selected),len(trials),len(edges)-1))
        event_edges = events.onset_s.to_numpy()[:,None]+edges
        for u,unit in enumerate(selected.itertuples()):
            if int(recording.units.iloc[unit.source_unit_row].id)!=unit.id:
                raise ValueError('Neuron identity does not match recording')
            spikes = recording.spikes(int(unit.source_unit_row))-origin
            if np.any(np.diff(spikes)<0):
                raise ValueError('Spike times must be sorted')
            counts = np.diff(np.searchsorted(spikes,event_edges,side='left'),axis=1)
            np.add.at(rates[u],lookup,counts)
        rates /= trials.bouts.to_numpy()[None,:,None]*dt
    averaged = np.empty_like(rates)
    for condition in CONDITIONS:
        indices = np.flatnonzero(trials.condition.eq(condition))
        for u in range(len(selected)):
            averaged[u,indices] = pd.DataFrame(rates[u,indices]).rolling(
                int(cfg.rolling_trials),center=True,min_periods=int(cfg.minimum_trials)).mean().to_numpy()
    metric = cfg.get('display_metric','row_zscore')
    if metric == 'spike_count':
        displayed = averaged*dt
        count_maximum = max(float(displayed.max()),1.)
        display_cache = {'mean_spike_counts':displayed}
    elif metric == 'row_zscore':
        centered = averaged-averaged.mean(axis=-1,keepdims=True)
        deviation = averaged.std(axis=-1,keepdims=True)
        displayed = np.divide(centered,deviation,out=np.full_like(centered,np.nan),where=deviation>1e-10)
        count_maximum = None
        display_cache = {'row_zscores':displayed}
    else:
        raise ValueError(f'Unknown display metric: {metric}')
    _,bout_ends = bout_end_summary(cfg)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/responses.npz',trial_rates_hz=rates,
        averaged_rates_hz=averaged,edges_s=edges,unit_ids=selected.id.to_numpy(),**display_cache)
    for u,unit in enumerate(selected.itertuples()):
        plot(cfg,unit,displayed[u],trials,edges,bout_ends,count_maximum=count_maximum)
    print(selected[['id','change_group','change_score']].to_string(index=False))
