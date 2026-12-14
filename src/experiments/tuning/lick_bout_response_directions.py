"""Learn separate onset/offset response subspaces from trial neuron embeddings."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.reduced_rank_response import (
    centered_statistics, coefficient_at_rank, decompose, error, predict,
    select_fraction, trial_splits,
)


def extract_trials(cfg, output):
    source = Path(cfg.source)
    trials = pd.read_csv(source/'trials.csv')
    units = pd.read_csv(source/'units.csv')
    dt = float(cfg.bin_size_s)
    smooth = int(cfg.smooth_bins)
    offsets = np.arange(round((cfg.before_s+cfg.after_s)/dt)+1)*dt-cfg.before_s
    edges = offsets[0]+(np.arange(len(offsets)+smooth)-smooth//2-.5)*dt
    records = []
    with Recording(cfg.recording) as rec:
        origin = float(rec.info['origin_s'])
        bounds = rec.intervals('behavior')-origin
        audited, _ = audit_trials(rec)
        audited = audited.set_index('stored_trial_index').loc[trials.stored_trial_index]
        assert audited.usable.all()
        np.testing.assert_allclose(audited.goCue_start_time, trials.goCue_start_time)
        np.testing.assert_array_equal(audited.animal_response, trials.animal_response)
        np.testing.assert_array_equal(audited.rewarded, trials.rewarded)
        source_units = rec.units.set_index('source_unit_row').loc[units.source_unit_row]
        np.testing.assert_array_equal(source_units.id, units.id)
        contacts = np.sort(np.r_[rec.events('left_lick'), rec.events('right_lick')])-origin
        starts = np.flatnonzero(np.r_[True, np.diff(contacts)>cfg.bout_gap_s])
        ends = np.r_[starts[1:]-1, len(contacts)-1]
        for i, tr in enumerate(trials.itertuples()):
            candidates = np.flatnonzero((contacts[starts]>=tr.goCue_start_time)
                                        & (contacts[starts]<tr.stop_time)
                                        & (ends-starts+1>=cfg.minimum_licks))
            row = dict(source_trial_row=i, stored_trial_index=tr.stored_trial_index,
                       condition=('left' if tr.animal_response==0 else 'right')
                                 + ('_reward' if tr.rewarded else '_omission'),
                       cue_time_s=tr.goCue_start_time, status='no_sustained_postcue_bout')
            if len(candidates):
                b = candidates[0]
                onset, offset = contacts[starts[b]], contacts[ends[b]]
                paired = all(any(t+edges[0]>=a and t+edges[-1]<=z for a,z in bounds)
                             for t in [onset, offset])
                # Boundary bouts are usable when the recording itself observes
                # the required quiet intervals; a neighboring lick is not needed.
                confirmed = any(onset-cfg.bout_gap_s>=a and offset+cfg.bout_gap_s<=z
                                for a,z in bounds)
                next_cue = trials.goCue_start_time.iloc[i+1] if i+1<len(trials) else np.inf
                row.update(onset_s=onset, offset_s=offset, duration_s=offset-onset,
                           lick_count=int(ends[b]-starts[b]+1), latency_s=onset-tr.goCue_start_time,
                           status='included' if paired and confirmed and offset<next_cue
                           else 'incomplete_or_crosses_next_cue')
            records.append(row)
        audit = pd.DataFrame(records)
        audit.to_csv(output/'trial_selection.csv', index=False)
        events = audit[audit.status.eq('included')].reset_index(drop=True)
        events['support_start_s'] = np.minimum(events.onset_s+edges[0], events.cue_time_s-1)
        events['support_stop_s'] = np.maximum(events.offset_s+edges[-1], events.cue_time_s+1)
        assert events.stored_trial_index.is_unique and events.onset_s.is_monotonic_increasing
        times = events[['onset_s','offset_s']].to_numpy().T
        firing = np.empty((2,len(events),len(units),len(offsets)), np.float32)
        for u, row in enumerate(units.itertuples()):
            spikes = rec.spikes(int(row.source_unit_row))-origin
            counts = np.diff(np.searchsorted(spikes, times[:,:,None]+edges, side='left'), axis=-1)
            firing[:,:,u] = np.lib.stride_tricks.sliding_window_view(counts,smooth,axis=-1).mean(-1)/dt
        lick_counts = np.diff(np.searchsorted(contacts,times[:,:,None]+edges,side='left'),axis=-1)
        lick_rate = np.lib.stride_tricks.sliding_window_view(lick_counts,smooth,axis=-1).mean(-1)/dt
        source_identity = rec.identity
    selected = events.source_trial_row.to_numpy()
    with np.load(source/'cache/trained_full.npz') as cache:
        np.testing.assert_array_equal(cache['unit_indices'], np.arange(len(units)))
        embeddings = cache['embedding'][selected].astype(np.float32)
    embeddings /= np.linalg.norm(embeddings,axis=-1,keepdims=True)
    embeddings = embeddings.mean(1)
    embeddings /= np.linalg.norm(embeddings,axis=-1,keepdims=True)
    with np.load(source/'cache/behavior_controls.npz') as cache:
        counts = cache['rates'][selected].sum(1)
    ti, ui = np.where(counts>0)
    x = embeddings[ti,ui].astype(float)
    points = pd.DataFrame(dict(trial_row=ti, unit_index=ui, unit_id=units.id.to_numpy()[ui],
                              stored_trial_index=events.stored_trial_index.to_numpy()[ti],
                              condition=events.condition.to_numpy()[ti], cue_spikes=counts[ti,ui]))
    assert np.isfinite(x).all() and np.isfinite(firing).all()
    np.testing.assert_allclose(np.linalg.norm(x,axis=-1),1,atol=2e-6)
    events.to_csv(output/'bout_trials.csv', index=False)
    units.to_csv(output/'units.csv', index=False)
    np.savez_compressed(output/'cache/trial_responses.npz', firing_hz=firing, lick_rate_hz=lick_rate,
                        offsets_s=offsets, embeddings=embeddings, cue_spikes=counts,
                        unit_id=units.id.to_numpy(), stored_trial_index=events.stored_trial_index.to_numpy())
    print(f'{len(events)} matched trials; {len(units)} neurons; {len(points):,} active neuron–trial embeddings',flush=True)
    print(events.groupby('condition').agg(trials=('onset_s','size'),median_duration_s=('duration_s','median')).to_string(),flush=True)
    return events, units, points, x, firing, lick_rate, offsets, source_identity


def group_means(values, groups):
    unique, inverse, counts = np.unique(groups,return_inverse=True,return_counts=True)
    result = np.zeros((len(unique),values.shape[1]))
    np.add.at(result,inverse,values)
    return result/counts[:,None], inverse


def fit_event(cfg, event, x, y, points, trials, output):
    condition = pd.Categorical(points.condition,categories=CONDITIONS).codes
    trial_index = points.trial_row.to_numpy()
    all_trials = np.arange(len(trials))
    ranks = [1,2,3,y.shape[1]]
    oof = np.full((len(ranks),len(y),y.shape[1]),np.nan,dtype=np.float32)
    baseline = np.full_like(y,np.nan)
    fold_records = []
    fold_id = np.full(len(y),-1)
    for fold, (train_trials,test_trials) in enumerate(trial_splits(trials,all_trials,cfg.folds)):
        train, test = np.isin(trial_index,train_trials), np.isin(trial_index,test_trials)
        fraction = select_fraction(x,y,condition,trial_index,trials,train_trials,cfg)
        stats = centered_statistics(x[train],y[train],condition[train])
        model = decompose(stats,fraction)
        validation = centered_statistics(x[test],y[test],condition[test],stats['means'])
        baseline[test] = model['means'][1][condition[test]]
        fold_id[test] = fold
        for j,rank in enumerate(ranks):
            oof[j,test] = predict(model,x[test],condition[test],rank)
            sse = error(validation,coefficient_at_rank(model,rank))
            fold_records.append(dict(event=event,fold=fold,rank=rank,train_trials=len(train_trials),
                                     test_trials=len(test_trials),fraction=fraction,alpha=model['alpha'],
                                     residual_r2=1-sse/validation['energy']))
        print(f'{event}: completed block {fold+1}/{cfg.folds}; ridge fraction {fraction:g}',flush=True)
    assert np.isfinite(oof).all() and np.isfinite(baseline).all() and (fold_id>=0).all()
    # Descriptive final axes use all available trials; their variance is reported separately.
    fraction = select_fraction(x,y,condition,trial_index,trials,all_trials,cfg)
    stats = centered_statistics(x,y,condition)
    model = decompose(stats,fraction)
    observed_groups, inverse = group_means(y,points.unit_index.to_numpy()*4+condition)
    baseline_groups, _ = group_means(baseline,points.unit_index.to_numpy()*4+condition)
    metrics = []
    for j,rank in enumerate(ranks):
        for c,name in [(-1,'pooled')]+list(enumerate(CONDITIONS)):
            mask = np.ones(len(y),bool) if c<0 else condition==c
            prediction = predict(model,x[mask],condition[mask],rank)
            fitted_base = model['means'][1][condition[mask]]
            for kind,estimated,base in [('full_fit',prediction,fitted_base),('heldout_trials',oof[j,mask],baseline[mask])]:
                metrics.append(dict(event=event,rank=rank,condition=name,estimate=kind,
                                    residual_r2=1-np.sum((y[mask]-estimated)**2)/np.sum((y[mask]-base)**2),
                                    observations=int(mask.sum())))
        predicted_groups, _ = group_means(oof[j],points.unit_index.to_numpy()*4+condition)
        metrics.append(dict(event=event,rank=rank,condition='pooled',estimate='heldout_mean_profiles',
                            residual_r2=1-np.sum((observed_groups-predicted_groups)**2)/np.sum((observed_groups-baseline_groups)**2),
                            observations=len(observed_groups)))
        # A separate descriptive diagnostic distinguishes stable tuning from trial changes.
        centered_y = y-observed_groups[inverse]
        centered_pred = oof[j]-predicted_groups[inverse]
        metrics.append(dict(event=event,rank=rank,condition='pooled',estimate='within_neuron_condition_trial_variation',
                            residual_r2=1-np.sum((centered_y-centered_pred)**2)/np.sum(centered_y**2),
                            observations=len(y)))
    model['fold_id'] = fold_id
    np.savez_compressed(output/f'cache/{event}_directions.npz',directions=model['directions'],
                        temporal_loadings=model['loadings'],condition_x_mean=model['means'][0],
                        condition_y_mean=model['means'][1],alpha=model['alpha'],fraction=model['fraction'],
                        eigenvalues=model['eigenvalues'],fold_id=fold_id,
                        heldout_rank3_prediction=oof[2],target=y.astype(np.float32))
    return model,metrics,fold_records


def plot_variance(output, metrics, models, offsets, n_trials, n_points):
    fig, axes = plt.subplots(2,2,figsize=(12,9))
    colors = ['#236b8e','#c96d35','#7c5197']
    for r,event in enumerate(['onset','offset']):
        ax = axes[r,0]
        for kind,label,style,color in [('full_fit','Fitted to all trials','--','#999999'),
                                       ('heldout_trials','Held-out single-trial responses','-','#236b8e'),
                                       ('heldout_mean_profiles','Held-out predictions · mean response profiles','-','#c96d35')]:
            table = metrics[(metrics.event==event)&(metrics.condition=='pooled')&(metrics.estimate==kind)&(metrics['rank']<=3)].sort_values('rank')
            ax.plot(table['rank'],100*table.residual_r2,'o',ls=style,color=color,label=label)
            if kind=='heldout_trials':
                for row in table.itertuples():
                    ax.annotate(f'{100*row.residual_r2:.1f}%',(row.rank,100*row.residual_r2),xytext=(0,10 if event=='offset' else -15),textcoords='offset points',ha='center',fontsize=9)
        ax.axhline(0,color='black',lw=.7)
        ax.set(xticks=[1,2,3],ylim=(-3,50),xlabel='Number of embedding directions',ylabel='Response variance explained (%)',title=f'LICKING {event.upper()} · cumulative explanatory power')
        ax.legend(frameon=False,fontsize=8,loc='best')
        for j in range(3):
            axes[r,1].plot(offsets,models[event]['loadings'][:,j],color=colors[j],label=f'Direction {j+1}')
        axes[r,1].axvline(0,color='black',ls='--',lw=.8)
        axes[r,1].axhline(0,color='gray',lw=.5)
        axes[r,1].set(xlabel=f'Time from bout {event} (s)',ylabel='Temporal loading (arbitrary units)',
                      title=f'Response patterns associated with the {event} directions',xlim=(-1,1))
        axes[r,1].legend(frameon=False)
    fig.suptitle(f'December 10 · embedding directions for licking onset and offset\n{n_trials} paired bouts · {n_points:,} neuron–trial observations',fontsize=16)
    fig.tight_layout(rect=(.01,.15,1,.92),h_pad=3)
    fig.text(.06,.025,'Target: square-root firing rate, centered across time within each neuron–trial response; 50-ms bins, 150-ms smoothing.\n'
             'Variance explained beyond a choice × outcome mean response. Orange averages held-out predictions before scoring; it is not single-trial R².\n'
             'Five chronological trial blocks; overlapping event windows purged; ridge selected inside training folds. Encoder is unchanged and saw this session.\n'
             'Separate reduced-rank ridge fits for onset/offset; shared slopes across four conditions. Temporal patterns shown from the full-data fit.\n'
             'Features: existing −1 to +1 s cue embeddings; zero-spike cue windows excluded. These are explanatory readouts, not prospective forecasts.',fontsize=9)
    fig.savefig(output/'onset_offset_direction_variance.png',dpi=180)
    plt.close(fig)


def plot_ordered(output, units, points, trials, x, firing, lick_rate, offsets, models):
    fig = plt.figure(figsize=(14,17))
    grid = fig.add_gridspec(4,2,left=.13,right=.86,top=.90,bottom=.10,hspace=.46,wspace=.38)
    colors = ['#c99419','#334b62','#7b3294','#008837','#bdbdbd']
    names = ['CP','ACB','D1','D2','Unlabeled']
    records = []
    for c,condition in enumerate(CONDITIONS):
        point_rows = np.flatnonzero(points.condition.eq(condition))
        part = points.iloc[point_rows]
        grouped = list(part.groupby('unit_index',sort=True))
        grouped = [(u,g) for u,g in grouped if len(g)>=5]
        for e,event in enumerate(['onset','offset']):
            direction = models[event]['directions'][:,0]
            direction = direction/np.linalg.norm(direction)
            means, scores, ids = [], [], []
            for u,g in grouped:
                means.append(firing[e,g.trial_row.to_numpy(),u].mean(0))
                scores.append(float(x[g.index].mean(0)@direction))
                ids.append(u)
            order = np.argsort(-np.asarray(scores),kind='stable')
            ids = np.asarray(ids)[order]
            curves = np.asarray(means)[order]
            centered = curves-curves.mean(1,keepdims=True)
            z = np.divide(centered,curves.std(1,keepdims=True),out=np.zeros_like(centered),where=curves.std(1,keepdims=True)>1e-9)
            sub = grid[c,e].subgridspec(2,1,height_ratios=[1,4],hspace=.1)
            top = fig.add_subplot(sub[0]); ax = fig.add_subplot(sub[1],sharex=top)
            trials_for_condition = trials.condition.eq(condition).to_numpy()
            top.plot(offsets,lick_rate[e,trials_for_condition].mean(0),color='#344c63')
            top.set(title=f'{condition.replace("_"," · ").upper()} · {event.upper()}\n{trials_for_condition.sum()} bouts · {len(ids)} neurons',ylabel='Licks/s')
            top.axvline(0,color='black',ls='--',lw=.7);top.tick_params(labelbottom=False)
            im = ax.imshow(z,aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-2.5,vmax=2.5,
                           extent=[offsets[0]-.025,offsets[-1]+.025,len(ids),0])
            ax.axvline(0,color='black',ls='--',lw=.7)
            ax.set(xlim=(-1,1),xlabel=f'Time from bout {event} (s)',ylabel='Direction 1 rank · high → low',
                   yticks=[.5,len(ids)-.5],yticklabels=[1,len(ids)])
            ax.tick_params(axis='y',pad=35,length=0)
            for left,column,labels,palette in [(-.08,'ccf_acronym',names[:2],colors[:2]),(-.045,'label',names[2:],colors[2:])]:
                codes = units.iloc[ids][column].map({name:i for i,name in enumerate(labels)})
                assert codes.notna().all()
                strip=ax.inset_axes([left,0,.025,1]);strip.imshow(codes.to_numpy()[:,None],aspect='auto',interpolation='nearest',cmap=ListedColormap(palette),vmin=-.5,vmax=len(labels)-.5);strip.set_axis_off()
            for rank,j in enumerate(order,1):
                records.append(dict(event=event,condition=condition,row_rank=rank,unit_id=int(units.id.iloc[grouped[j][0]]),
                                    axis_score=scores[j],trials=len(grouped[j][1])))
    fig.suptitle('Licking-bout PSTHs · ordered by the separately fitted onset and offset directions',fontsize=16,y=.98)
    fig.legend(handles=[Patch(facecolor=color,label=name) for name,color in zip(names,colors)],loc='upper center',bbox_to_anchor=(.5,.96),ncol=5,frameon=False)
    fig.colorbar(im,cax=fig.add_axes([.92,.32,.015,.38]),label='Within-row z-score of trial-averaged firing rate',extend='both')
    fig.text(.075,.025,'Each column uses its own first embedding direction, shared across all four conditions; rows can differ between columns.\n'
             'Full-data descriptive ordering, not an independent validation. Unit scores average active cue embeddings over the same trials as its PSTH.\n'
             'First post-cue bout with ≥3 licks; gaps >0.5 s separate bouts; offset = final lick. One paired onset/offset per included trial.\n'
             'Colors show raw-Hz PSTH shape, standardized within each row. Fitting uses centered square-root firing-rate responses.',fontsize=10)
    fig.savefig(output/'psth_by_onset_offset_directions.png',dpi=180);plt.close(fig)
    pd.DataFrame(records).to_csv(output/'psth_row_order.csv',index=False)


def run(cfg):
    output = Path(cfg.output)
    (output/'cache').mkdir(parents=True,exist_ok=True)
    trials,units,points,x,firing,lick_rate,offsets,identity = extract_trials(cfg,output)
    ti,ui = points.trial_row.to_numpy(),points.unit_index.to_numpy()
    models,metrics,folds = {},[],[]
    with threadpool_limits(limits=cfg.cpu_threads):
        for e,event in enumerate(['onset','offset']):
            y = np.sqrt(firing[e,ti,ui].astype(float))
            y -= y.mean(1,keepdims=True)
            model,table,validation = fit_event(cfg,event,x,y,points,trials,output)
            models[event] = model;metrics.extend(table);folds.extend(validation)
            normalized = model['directions'][:,:3]/np.linalg.norm(model['directions'][:,:3],axis=0)
            for j in range(3):
                points[f'{event}_direction_{j+1}'] = x@normalized[:,j]
        table = pd.DataFrame(metrics)
        table.to_csv(output/'variance_explained.csv',index=False)
        pd.DataFrame(folds).to_csv(output/'cross_validation_folds.csv',index=False)
        points.to_csv(output/'neuron_trial_scores.csv',index=False)
        plot_variance(output,table,models,offsets,len(trials),len(points))
        plot_ordered(output,units,points,trials,x,firing,lick_rate,offsets,models)
    settings = OmegaConf.to_container(cfg,resolve=True)
    settings.update(source_identity=identity,target='sqrt(Hz), temporal mean removed within each neuron-trial',
                    variance_denominator='Squared error of training choice-outcome mean curve',
                    feature='L2-normalize each cue phase embedding, mean phases, L2-normalize mean',
                    validation='Nested chronological trial blocks with overlapping support purged; pretrained encoder unchanged',
                    embedding_sha256=sha256(Path(cfg.source)/'cache/trained_full.npz'))
    OmegaConf.save(OmegaConf.create(settings),output/'config.yaml')
    print(table[(table.condition=='pooled')&(table['rank']<=3)].to_string(index=False),flush=True)
