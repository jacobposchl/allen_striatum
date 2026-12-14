"""Test firing-rate ordering of neuron distances from original-space centroids."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from omegaconf import OmegaConf


def quantiles(rates, distance, bins):
    rows=[]
    for i,indices in enumerate(np.array_split(np.argsort(rates,kind='stable'),bins)):
        rows.append(dict(rate_bin=i+1,neurons=len(indices),rate_median_hz=np.median(rates[indices]),
            rate_min_hz=rates[indices].min(),rate_max_hz=rates[indices].max(),
            distance_median=np.median(distance[indices]),distance_q25=np.quantile(distance[indices],.25),
            distance_q75=np.quantile(distance[indices],.75)))
    return pd.DataFrame(rows)


def run(source):
    source=Path(source);cfg=OmegaConf.load(source/'config.yaml')
    output=source/'neuron_radial_geometry';output.mkdir(exist_ok=True)
    epochs=[0,int(cfg.epochs)];arrays={epoch:[] for epoch in epochs};tables=[]
    keys=['session','unit_id','source_unit_row']
    for record in pd.read_csv(source/'recordings.csv').itertuples():
        units=pd.read_csv(source/'recordings'/record.session/'units.csv')
        tables.append(pd.DataFrame(dict(session=record.session,unit_id=units.id,source_unit_row=units.source_unit_row)))
        for epoch in epochs:
            with np.load(source/'epochs'/f'epoch_{epoch:02d}'/f'{record.session}_embeddings.npz') as z:
                value=z['static_embeddings'].astype(np.float64)
            if len(value)!=len(units): raise ValueError('Latent/unit count mismatch')
            arrays[epoch].append(value)
    arrays={epoch:np.concatenate(values) for epoch,values in arrays.items()}
    metadata=pd.read_csv(source/'joint_neuron_latent_maps/neuron_umap_coordinates.csv').drop(columns=['umap_1','umap_2'])
    frame=pd.concat(tables,ignore_index=True).merge(metadata,on=keys,how='left',validate='one_to_one',sort=False)
    if frame.isna().any().any(): raise ValueError('Missing neuron metadata')
    rates=frame.firing_rate_hz.to_numpy()
    masks={'All neurons':np.ones(len(frame),dtype=bool),'CP':frame.region.eq('CP').to_numpy(),'ACB':frame.region.eq('ACB').to_numpy()}
    distances={};summaries=[];binned=[];session_rows=[]
    for epoch,values in arrays.items():
        if not np.isfinite(values).all(): raise ValueError('Nonfinite neuron identities')
        norms=np.linalg.norm(values,axis=1)
        frame[f'epoch_{epoch}_origin_distance']=norms
        for group,mask in masks.items():
            x=values[mask];center=x.mean(0)
            radius=np.linalg.norm(x-center,axis=1)
            # Verify the radial calculation independently through the dot-product identity.
            expected=(x*x).sum(1)+(center*center).sum()-2*(x@center)
            np.testing.assert_allclose(radius**2,expected,rtol=1e-12,atol=1e-12)
            # Leaving the query neuron out of its centroid scales every radius equally.
            other_center=(x.sum(0)-x)/(len(x)-1)
            np.testing.assert_allclose(np.linalg.norm(x-other_center,axis=1),radius*len(x)/(len(x)-1),rtol=1e-12,atol=1e-12)
            distances[epoch,group]=radius
            summaries.append(dict(epoch=epoch,population=group,neurons=len(x),
                centroid_rate_spearman=float(spearmanr(rates[mask],radius).statistic),
                origin_radius_min=norms[mask].min(),origin_radius_max=norms[mask].max(),
                centroid_norm=np.linalg.norm(center)))
            bins=quantiles(rates[mask],radius,5);bins.insert(0,'population',group);bins.insert(0,'epoch',epoch);binned.append(bins)
            field='pooled_centroid_distance' if group=='All neurons' else 'region_centroid_distance'
            frame.loc[mask,f'epoch_{epoch}_{field}']=radius
        for session,g in frame.groupby('session',sort=False):
            x=values[g.index];radius=np.linalg.norm(x-x.mean(0),axis=1)
            frame.loc[g.index,f'epoch_{epoch}_session_centroid_distance']=radius
            session_rows.append(dict(epoch=epoch,session=session,neurons=len(g),
                centroid_rate_spearman=float(spearmanr(g.firing_rate_hz,radius).statistic) if len(g)>=10 else np.nan))
    summary=pd.DataFrame(summaries);sessions=pd.DataFrame(session_rows)
    frame.to_csv(output/'neuron_radial_distances.csv',index=False)
    summary.to_csv(output/'population_correlations.csv',index=False)
    pd.concat(binned,ignore_index=True).to_csv(output/'firing_rate_quintiles.csv',index=False)
    sessions.to_csv(output/'session_correlations.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(17,10.5))
    color={'CP':'#3976af','ACB':'#e68a37'}
    final=int(cfg.epochs)
    for ax,(group,mask) in zip(axes[0],masks.items()):
        radius=distances[final,group]
        ax.scatter(np.log1p(rates[mask]),radius,c=frame.loc[mask,'region'].map(color),s=12,alpha=.48,linewidths=0)
        bins=quantiles(rates[mask],radius,10)
        x=np.log1p(bins.rate_median_hz)
        ax.plot(x,bins.distance_median,'o-',color='#202c3b',ms=4,lw=2,label='Rate-bin median')
        ax.fill_between(x,bins.distance_q25,bins.distance_q75,color='#202c3b',alpha=.10,label='Middle 50%')
        rho=summary.loc[(summary.epoch==final)&(summary.population==group),'centroid_rate_spearman'].iloc[0]
        ax.set(title=f'{group}: own population centroid\nn={mask.sum():,} · Spearman ρ={rho:.2f}',ylabel='Distance from centroid (128D Euclidean)')
        ax.legend(frameon=False,fontsize=9)
    ax=axes[1,0]
    for epoch,color_value,label in [(0,'#969fa8','Pretrained nuCLR'),(final,'#237fa5','After fine-tuning')]:
        bins=quantiles(rates,distances[epoch,'All neurons'],10)
        ax.plot(np.log1p(bins.rate_median_hz),bins.distance_median,'o-',color=color_value,label=label,ms=4)
    ax.set(title='Pooled radial trend before / after',ylabel='Median distance from own centroid')
    ax.legend(frameon=False,fontsize=9)
    ax=axes[1,1]
    norms=frame[f'epoch_{final}_origin_distance'].to_numpy()
    ax.scatter(np.log1p(rates),norms,c=frame.region.map(color),s=10,alpha=.6,linewidths=0)
    reference=np.sqrt(arrays[final].shape[1]);ax.axhline(reference,color='#596674',ls=':',label='√128')
    ax.set(title='Distance from the origin stays constant',ylabel='Original vector length',ylim=(reference-.01,reference+.01))
    ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    ax.text(.03,.10,f'Range: {norms.min():.6f}–{norms.max():.6f}',transform=ax.transAxes,fontsize=10)
    ax=axes[1,2]
    final_sessions=sessions[(sessions.epoch==final)&sessions.centroid_rate_spearman.notna()]
    ax.barh(final_sessions.session,final_sessions.centroid_rate_spearman,color='#3976af')
    ax.axvline(0,color='#999999',lw=.8)
    ax.set(title='Each session uses its own centroid',xlabel='Spearman ρ: firing rate vs radius',xlim=(0,1))
    ax.invert_yaxis()
    for ax in [*axes[0],axes[1,0],axes[1,1]]:
        ticks=np.array([0,1,3,10,30,100]);ticks=ticks[ticks<=rates.max()]
        ax.set(xticks=np.log1p(ticks),xticklabels=[str(t) for t in ticks],xlabel='Full-session mean firing rate (Hz; log spacing)')
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Is firing rate ordered by distance from the neuron-population centroid?',fontsize=18,weight='bold',y=.985)
    fig.text(.04,.015,'All calculations use original 128D neuron latents. Each population, session, and epoch has its own arithmetic-mean centroid.\n'
             'Binned curves show ten equal-count rate bins; shaded bands are interquartile ranges, not confidence intervals.\n'
             'Session correlations require ≥10 neurons (April 8 has four and is omitted from that panel). No UMAP/PCA distances used.',fontsize=10,color='#526171')
    fig.tight_layout(rect=(0,.10,1,.95));fig.savefig(output/'centroid_distance_vs_firing_rate.png',dpi=180,facecolor='white');plt.close(fig)
    print(summary.round(6).to_string(index=False),flush=True)
    print('Final pooled firing-rate quintiles:\n'+pd.concat(binned).query('epoch==@final and population=="All neurons"').round(4).to_string(index=False),flush=True)
    print(f'Completed: {output}',flush=True)
