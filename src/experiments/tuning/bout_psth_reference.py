"""Sort bout PSTHs by zero-lag response-shape correlation with a reference unit."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.data.recording import Recording
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def extend_window(cfg, after_s):
    """Recompute original selected bouts over a longer, behavior-contained window."""
    from omegaconf import OmegaConf
    source = Path(cfg.output)
    output = source/f'psth_minus1_to_plus{after_s:g}s'
    (output/'cache').mkdir(parents=True,exist_ok=True)
    units = pd.read_csv(source/'units.csv')
    support = pd.read_csv(source/'psth_unit_support.csv')
    pairs = pd.read_csv(source/'psth_selected_unit_bouts.csv')
    events = pd.read_csv(source/'psth_bout_events.csv')
    dt = float(cfg.bin_size_s); smoothing = int(cfg.smooth_bins); half = smoothing//2
    offsets = -1 + np.arange(round((1+after_s)/dt)+1)*dt
    edges = offsets[0]+(np.arange(len(offsets)+2*half+1)-half-.5)*dt
    rates = np.full((4,len(units),len(offsets)),np.nan)
    with Recording(cfg.recording) as rec:
        origin = float(rec.info['origin_s'])
        bounds = rec.intervals('behavior')-origin
        times = events.onset_s.to_numpy()
        eligible = np.zeros(len(events),bool)
        for start,stop in bounds:
            eligible |= (times+edges[0]>=start)&(times+edges[-1]<=stop)
        old_count = len(pairs)
        pairs = pairs[pairs.event_index.isin(events.loc[eligible,'event_index'])].copy()
        for u in support.unit_index.unique():
            spikes = rec.spikes(int(units.iloc[u].source_unit_row))-origin
            for c,condition in enumerate(CONDITIONS):
                matched = pairs[pairs.unit_index.eq(u)&pairs.condition.eq(condition)]
                if matched.empty:
                    continue
                event_times = events.set_index('event_index').loc[matched.event_index,'onset_s'].to_numpy()
                counts = np.diff(np.searchsorted(spikes,event_times[:,None]+edges,side='left'),axis=1)
                peri = np.lib.stride_tricks.sliding_window_view(counts,smoothing,axis=1).mean(-1)/dt
                trials = matched.trial_index.to_numpy()
                rates[c,u] = np.stack([peri[trials==t].mean(0) for t in np.unique(trials)]).mean(0)
    for row in support.itertuples():
        matched = pairs[pairs.condition.eq(row.condition)&pairs.unit_id.eq(row.unit_id)]
        if matched.empty:
            raise ValueError(f'No full-window bouts for unit {row.unit_id}: {row.condition}')
        support.loc[row.Index,'trials'] = matched.trial_index.nunique()
        support.loc[row.Index,'bouts'] = len(matched)
    defined = np.isfinite(rates).all(-1)
    centered = rates[defined]-rates[defined].mean(-1,keepdims=True)
    scale = rates[defined].std(-1,keepdims=True)
    values = np.full_like(rates,np.nan)
    values[defined] = np.divide(centered,scale,out=np.zeros_like(centered),where=scale>1e-9)
    # The common time bins must reproduce the original rates if no bouts were lost.
    if len(pairs)==old_count:
        with np.load(source/'cache/bout_onset_trial_psth.npz') as old:
            # Original event averages were accumulated in float32.
            np.testing.assert_allclose(rates[:,:,:len(old['offsets_s'])],old['mean_rate_hz'],rtol=1e-6,atol=1e-5,equal_nan=True)
    np.savez_compressed(output/'cache/bout_onset_trial_psth.npz',mean_rate_hz=rates,row_zscore=values,offsets_s=offsets)
    units.to_csv(output/'units.csv',index=False)
    support.to_csv(output/'psth_unit_support.csv',index=False)
    pairs.to_csv(output/'psth_selected_unit_bouts.csv',index=False)
    events.to_csv(output/'psth_bout_events.csv',index=False)
    print(f'Extended to {after_s:g} s: excluded {old_count-len(pairs)} unit–bout pairs at behavior boundaries',flush=True)
    result = OmegaConf.create(OmegaConf.to_container(cfg,resolve=True))
    result.output = str(output)
    return result


def run(cfg, reference_id=598, embedding_order=None):
    output = Path(cfg.output)
    units = pd.read_csv(output/'units.csv')
    support = pd.read_csv(output/'psth_unit_support.csv')
    pairs = pd.read_csv(output/'psth_selected_unit_bouts.csv')
    events = pd.read_csv(output/'psth_bout_events.csv').set_index('event_index')
    with np.load(output/'cache/bout_onset_trial_psth.npz') as cache:
        rates, values, offsets = cache['mean_rate_hz'], cache['row_zscore'], cache['offsets_s']
    dt = float(cfg.bin_size_s); smoothing = int(cfg.smooth_bins); half = smoothing//2
    edges = offsets[0]+(np.arange(len(offsets)+2*half+1)-half-.5)*dt
    with Recording(cfg.recording) as rec:
        reference = rec.units[rec.units.id.astype(str).eq(str(reference_id))]
        if len(reference)!=1:
            raise ValueError('Reference must identify exactly one neuron')
        reference = reference.iloc[0]
        spikes = rec.spikes(int(reference.source_unit_row))-float(rec.info['origin_s'])
        counts = np.diff(np.searchsorted(spikes,events.onset_s.to_numpy()[:,None]+edges,side='left'),axis=1)
    reference_rates = np.lib.stride_tricks.sliding_window_view(counts,smoothing,axis=1).mean(-1)/dt
    assert np.array_equal(events.index,np.arange(len(events)))
    reference_name = f'{reference.ccf_acronym} neuron {reference_id}'
    records=[]; reference_curves={}; pooled_curves={}
    for c, condition in enumerate(CONDITIONS):
        for row in support[support.condition.eq(condition)].itertuples():
            matched = pairs[pairs.condition.eq(condition)&pairs.unit_id.eq(row.unit_id)]
            assert not matched.event_index.duplicated().any()
            trials = matched.trial_index.unique()
            assert len(trials)==row.trials and len(matched)==row.bouts
            curve = np.stack([reference_rates[matched.loc[matched.trial_index.eq(t),'event_index'].to_numpy()].mean(0) for t in trials]).mean(0)
            target = rates[c,row.unit_index]
            correlation = np.corrcoef(target,curve)[0,1] if target.std()>1e-9 and curve.std()>1e-9 else np.nan
            reference_curves[f'{condition}_{row.unit_id}']=curve
            records.append(dict(condition=condition,unit_id=row.unit_id,unit_index=row.unit_index,
                                correlation=correlation,trials=len(trials),bouts=len(matched)))
        matched = pairs[pairs.condition.eq(condition)].drop_duplicates('event_index')
        pooled_curves[condition] = np.stack([reference_rates[g.event_index.to_numpy()].mean(0) for _,g in matched.groupby('trial_index')]).mean(0)
    table=pd.DataFrame(records)
    if embedding_order is not None:
        table=table.merge(embedding_order,on=['condition','unit_id'],how='left',validate='one_to_one')
        assert table.embedding_score.notna().all()
    sort_column='correlation' if embedding_order is None else 'embedding_score'
    suffix='' if embedding_order is None else '_shared_embedding'
    fig=plt.figure(figsize=(14,12))
    grid=fig.add_gridspec(2,2,left=.14,right=.86,top=.87,bottom=.16,hspace=.35,wspace=.42)
    names=['CP','ACB','D1','D2','Unlabeled'];colors=['#c99419','#334b62','#7b3294','#008837','#bdbdbd']
    ordered=[]
    for c, condition in enumerate(CONDITIONS):
        sub=grid[c//2,c%2].subgridspec(2,1,height_ratios=[1,5],hspace=.12)
        refax=fig.add_subplot(sub[0]);ax=fig.add_subplot(sub[1],sharex=refax)
        refax.plot(offsets,pooled_curves[condition],color='#333333',lw=1.5)
        refax.axvline(0,color='black',ls='--',lw=.7)
        refax.set(ylabel='598 (Hz)',title=condition.replace('_',' · ').upper())
        refax.tick_params(labelbottom=False)
        part=table[table.condition.eq(condition)].sort_values([sort_column,'unit_id'],ascending=[False,True],na_position='last').copy()
        part['row_rank']=np.arange(1,len(part)+1);ordered.append(part)
        ids=part.unit_index.to_numpy()
        np.testing.assert_array_equal(part.unit_id,units.iloc[ids].id)
        assert part[sort_column].dropna().is_monotonic_decreasing
        im=ax.imshow(values[c,ids],aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-2.5,vmax=2.5,
                     extent=[offsets[0]-dt/2,offsets[-1]+dt/2,len(ids),0])
        for x,column,labels,palette in [(-.08,'ccf_acronym',names[:2],colors[:2]),(-.045,'label',names[2:],colors[2:])]:
            codes=units.iloc[ids][column].map({label:i for i,label in enumerate(labels)})
            assert codes.notna().all()
            strip=ax.inset_axes([x,0,.025,1])
            strip.imshow(codes.to_numpy()[:,None],aspect='auto',interpolation='nearest',cmap=ListedColormap(palette),vmin=-.5,vmax=len(labels)-.5)
            strip.set_axis_off()
        corr=ax.inset_axes([1.02,0,.13,1])
        corr.plot(part.correlation,np.arange(len(part))+.5,color='#333333',lw=1)
        corr.axvline(0,color='#999999',lw=.7)
        corr.set(xlim=(-1,1),ylim=(len(part),0),xticks=[-1,0,1],yticks=[],xlabel='r')
        corr.tick_params(labelsize=8)
        ax.axvline(0,color='black',ls='--',lw=.8)
        ticks=np.array([0,len(ids)//2,len(ids)-1])
        ax.set(yticks=ticks+.5,yticklabels=ticks+1,xlim=(offsets[0],offsets[-1]),xticks=np.arange(offsets[0],offsets[-1]+.01,1),
               xlabel='Time from licking-bout onset (s)',ylabel=f'Neuron rank · {"correlation" if embedding_order is None else "shared direction"} high → low')
        ax.tick_params(axis='y',pad=40,length=0)
        print(f'{condition}: {len(part)} neurons; r range {part.correlation.min():.3f} to {part.correlation.max():.3f}; undefined {part.correlation.isna().sum()}')
    title=f'correlation with {reference_name}' if embedding_order is None else 'shared embedding direction'
    fig.suptitle(f'Bout-onset PSTHs · ordered by {title}',fontsize=17)
    fig.legend(handles=[Patch(facecolor=color,label=name) for name,color in zip(names,colors)],loc='upper center',bbox_to_anchor=(.5,.95),ncol=5,frameon=False)
    fig.colorbar(im,cax=fig.add_axes([.94,.29,.014,.43]),label='Within-row z-score of trial-averaged firing rate',extend='both')
    order_note=(f'Order: Pearson correlation across {offsets[0]:g} to +{offsets[-1]:g} s of the trial-averaged bout-onset response; highest at top.\n'
                if embedding_order is None else
                'Order: one pooled 128D embedding direction, highest score at top; same fitted weights across all four conditions.\n'
                'Scores average nonzero-spike cue-window embeddings over each neuron’s contributing PSTH trials. Descriptive, full-fit ordering.\n')
    fig.text(.08,.035,order_note+
             'For each striatal neuron, reference 598 uses exactly the same bouts and equally weighted trials as that neuron.\n'
             'Top traces: reference response over the union of included bouts per condition. Right curves: each row’s correlation.\n'
             '50-ms bins; 150-ms smoothing. Colors z-scored across the displayed window. Undefined correlations placed last.\n'
             'Response-shape similarity, not trial-to-trial noise correlation or evidence of direct connectivity.',fontsize=10)
    fig.savefig(output/f'bout_onset_psth_reference_{reference_id}_order{suffix}.png',dpi=180);plt.close(fig)
    pd.concat(ordered).to_csv(output/f'psth_reference_{reference_id}_row_order{suffix}.csv',index=False)
    if embedding_order is None:
        np.savez_compressed(output/f'cache/psth_reference_{reference_id}_curves.npz',offsets_s=offsets,**reference_curves)
