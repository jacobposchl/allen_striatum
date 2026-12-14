"""Bout-onset heatmaps and matched-window comparisons with all-lick timing."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np
import pandas as pd
from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.lick_timing_cluster_patterns import finite_median


def run(cfg, reference_cfg):
    output, reference = Path(cfg.output), Path(reference_cfg.output)
    current, old = np.load(output/'cache/profiles.npz'), np.load(reference/'cache/profiles.npz')
    units = pd.read_csv(output/'units.csv')
    np.testing.assert_array_equal(units.id,pd.read_csv(reference/'units.csv').id)
    np.testing.assert_array_equal(current['starts'],old['starts'])
    membership = pd.read_csv(output/'cluster_membership.csv')
    selection = pd.read_csv(output/'cluster_number_comparison.csv')
    lag, r = current['lag'], current['signed_r']
    centers = (current['starts']+current['stops'])/120
    half = np.median(np.diff(centers))/2
    cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#dddddd')
    norm = SymLogNorm(linthresh=.05,vmin=-1,vmax=1)
    fig, axes = plt.subplots(2,2,figsize=(14,11),sharex=True)
    rows, paired, summary = [], [], []
    for c,(condition,ax) in enumerate(zip(CONDITIONS,axes.ravel())):
        part=membership.loc[membership.condition.eq(condition)&membership.cluster.gt(0)].copy()
        part['median_lag']=np.nanmedian(lag[c,part.unit_index],axis=1)
        part=part.sort_values(['cluster','median_lag'])
        ids=part.unit_index.to_numpy()
        im=ax.imshow(lag[c,ids],aspect='auto',interpolation='nearest',cmap=cmap,norm=norm,
                     extent=[centers[0]-half,centers[-1]+half,len(ids),0])
        ticks,labels=[],[]
        for group in sorted(part.cluster.unique()):
            positions=np.flatnonzero(part.cluster.to_numpy()==group)
            ticks.append((positions[0]+positions[-1]+1)/2)
            labels.append(f'C{group}\nn={len(positions)}')
            if positions[0]: ax.axhline(positions[0],color='black',lw=1)
            selected=ids[positions]
            med=finite_median(lag[c,selected]); med[np.isfinite(lag[c,selected]).sum(0)<3]=np.nan
            for t,v in zip(centers,med):
                rows.append(dict(condition=condition,cluster=group,center_min=t,median_peak_lag_s=v))
            good=np.isfinite(lag[c,selected])
            summary.append(dict(condition=condition,cluster=group,units=len(selected),
                                median_unit_lag_s=float(np.median(np.nanmedian(lag[c,selected],axis=1))),
                                positive_peak_fraction=float(np.mean(r[c,selected][good]>0)),
                                silhouette=float(selection.loc[selection.condition.eq(condition),'silhouette'].max())))
        rr,tt=np.where(np.isfinite(lag[c,ids]) & (r[c,ids]<0))
        ax.scatter(centers[tt],rr+.5,c='black',s=3,marker='.')
        ax.set(yticks=ticks,yticklabels=labels,xlim=(0,75),xticks=[0,15,30,45,60,75],
               xlabel='Recording time (min)',ylabel='Units grouped by onset-lag trajectory',
               title=f'{condition.replace("_"," · ").upper()} · {len(ids)} units')
        for u in range(len(units)):
            shared=np.isfinite(lag[c,u]) & np.isfinite(old['lag'][c,u])
            if shared.sum()<3: continue
            paired.append(dict(condition=condition,unit_id=units.id.iloc[u],shared_windows=int(shared.sum()),
                               all_lick_median_lag_s=float(np.median(old['lag'][c,u,shared])),
                               bout_median_lag_s=float(np.median(lag[c,u,shared])),
                               mean_abs_change_s=float(np.mean(abs(lag[c,u,shared]-old['lag'][c,u,shared])))))
    fig.suptitle('Licking-bout onset · local peak-lag groups',fontsize=18)
    fig.subplots_adjust(left=.09,right=.87,top=.91,bottom=.15,hspace=.28,wspace=.25)
    cax=fig.add_axes([.91,.25,.016,.5]); ticks=[-1,-.5,-.2,-.1,-.05,0,.05,.1,.2,.5,1]
    bar=fig.colorbar(im,cax=cax,ticks=ticks,label='Peak lag relative to bout onset (s) · symmetric log')
    bar.ax.set_yticklabels([f'{t:g}' for t in ticks])
    fig.text(.09,.045,'Onset = first lick after >0.5 s without either-spout licking; bouts detected before trial filtering.\n'
             '5-min windows every 2.5 min; ≥5 onsets from ≥5 trials, ≥20 s exposure, |r| ≥0.15. Near-zero units retained.\n'
             'Blue = neural lead; red = neural follow; black dots = negative correlation. Maximum absolute correlation within ±1 s.\n'
             'Groups are descriptive; clustering partitions trajectories and does not establish distinct biological populations.',fontsize=10)
    fig.savefig(output/'bout_onset_timing_groups.png',dpi=180); plt.close(fig)
    paired=pd.DataFrame(paired); paired.to_csv(output/'matched_all_lick_comparison.csv',index=False)
    summary=pd.DataFrame(summary); summary.to_csv(output/'bout_group_interpretation.csv',index=False)
    trajectories=pd.DataFrame(rows)
    fig,axes=plt.subplots(2,2,figsize=(12,9),sharex=True,sharey=True)
    for condition,ax in zip(CONDITIONS,axes.ravel()):
        for group,part in trajectories.loc[trajectories.condition.eq(condition)].groupby('cluster'):
            n=summary.loc[summary.condition.eq(condition)&summary.cluster.eq(group),'units'].iloc[0]
            ax.plot(part.center_min,part.median_peak_lag_s,'-o',ms=3,label=f'C{group} · {n} units')
        ax.axhline(0,c='gray',lw=.8)
        ax.set(title=condition.replace('_',' · ').upper(),ylim=(-1,1),xlabel='Recording time (min)',ylabel='Median peak lag from bout onset (s)')
        ax.legend(frameon=False)
    fig.suptitle('Do near-onset and delayed timing groups remain?',fontsize=17)
    fig.tight_layout(rect=(0,.07,1,.94))
    fig.text(.08,.025,'Group medians across eligible units at each window; contributing units may change. Overlapping 5-min windows.\n'
             'Negative = before bout onset; positive = after. A near-zero group is not an exclusively pre-onset population.',fontsize=10)
    fig.savefig(output/'bout_onset_group_trajectories.png',dpi=180);plt.close(fig)
    print(summary.to_string(index=False))
    print('Matched-window median lag comparisons:')
    print(paired.groupby('condition')[['all_lick_median_lag_s','bout_median_lag_s','mean_abs_change_s']].median().to_string())
