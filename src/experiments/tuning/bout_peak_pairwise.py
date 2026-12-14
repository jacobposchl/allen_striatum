"""Pairwise coupling of bout-relative peak-timing trajectories across conditions."""
import numpy as np
import pandas as pd
from scipy.fft import rfft, irfft, next_fast_len
from scipy.stats import false_discovery_control
from scipy.cluster.hierarchy import linkage, leaves_list
import networkx as nx
from scipy.spatial.distance import squareform
from omegaconf import OmegaConf
from src.data.io import resolve


def shifted_pair_correlations(values, pairs, minimum_count=40):
    """Pearson r at all circular lags, pairwise-complete with masks shifted too."""
    valid = np.isfinite(values).astype(float)
    values = np.nan_to_num(values)
    features = [rfft(x, axis=1) for x in (valid, values, values**2)]
    n = values.shape[1]
    sums = []
    for a, b in [(0,0),(1,0),(0,1),(2,0),(0,2),(1,1)]:
        sums.append(irfft(features[a][pairs[:,0]] * features[b][pairs[:,1]].conj(), n=n, axis=1))
    count, sx, sy, xx, yy, xy = sums
    count = np.rint(count)
    safe = np.maximum(count, 1)
    vx, vy = np.maximum(xx-sx*sx/safe,0), np.maximum(yy-sy*sy/safe,0)
    covariance = xy-sx*sy/safe
    good = (count>=minimum_count)&(vx>1e-10)&(vy>1e-10)
    result = np.divide(covariance,np.sqrt(vx*vy),out=np.full_like(xy,np.nan),where=good)
    return np.clip(result,-1,1), count[:,0].astype(int)


def combined_shift_tail(lag_correlations, observed_sum, step=.001):
    """Convolve independent condition shift distributions; conservative quantization.

    Quantizing each r changes the sum by at most k*step/2. Enlarging the tail
    by that amount bounds the exact circular-shift tail probability above.
    Each array is pairs x lags; all-NaN rows denote excluded conditions.
    """
    batch=len(observed_sum); width=int(round(2/step))+1
    size=next_fast_len(len(lag_correlations)*(width-1)+1)
    spectrum=np.ones((batch,size//2+1),complex)
    k=np.zeros(batch,int); combinations=np.ones(batch,float)
    for correlations in lag_correlations:
        present=np.isfinite(correlations).all(axis=1)
        histogram=np.zeros((batch,size))
        histogram[~present,0]=1
        rows=np.flatnonzero(present)
        bins=np.rint((correlations[present]+1)/step).astype(int)
        np.add.at(histogram,(np.repeat(rows,correlations.shape[1]),bins.ravel()),1/correlations.shape[1])
        spectrum *= rfft(histogram,axis=1)
        k += present; combinations *= np.where(present,correlations.shape[1],1)
    distribution=np.maximum(irfft(spectrum,n=size,axis=1),0)
    distribution/=distribution.sum(axis=1,keepdims=True)
    centers=np.arange(size)*step-k[:,None]
    threshold=np.maximum(abs(observed_sum)-k*step/2-1e-12,0)
    p=np.where(abs(centers)>=threshold[:,None],distribution,0).sum(axis=1)
    return np.clip(np.maximum(p,1/combinations),0,1)


def zero_lag_correlations(values, pairs, minimum_count=20):
    x,y=values[pairs[:,0]],values[pairs[:,1]]
    good=np.isfinite(x)&np.isfinite(y);count=good.sum(1)
    x=np.where(good,x,0);y=np.where(good,y,0)
    sx,sy=x.sum(1),y.sum(1);safe=np.maximum(count,1)
    vx=(x*x).sum(1)-sx*sx/safe;vy=(y*y).sum(1)-sy*sy/safe
    result=np.divide((x*y).sum(1)-sx*sy/safe,np.sqrt(np.maximum(vx*vy,0)),
        out=np.full(len(pairs),np.nan),where=(count>=minimum_count)&(vx>1e-10)&(vy>1e-10))
    return np.clip(result,-1,1)


def run(config_path, coverage=.8, minimum_count=40, minimum_conditions=3, step=.001):
    cfg=OmegaConf.load(resolve(config_path));root=resolve(cfg.output)
    if int(cfg.rolling_trials) != 5:
        raise ValueError('This analysis expects the five-trial peak-timing cache')
    if not 0 < coverage <= 1 or minimum_count < 3 or not 1 <= minimum_conditions <= 4:
        raise ValueError('Invalid pairwise coverage or support settings')
    if step <= 0 or not np.isclose(2/step, round(2/step)):
        raise ValueError('Null grid step must divide the correlation range of two')
    output=root/'pairwise_correlations';output.mkdir(exist_ok=True)
    with np.load(root/'cache/peak_timing.npz') as data:
        latency,boundary,counts,ids,conditions=(data[k] for k in ['latency_s','boundary_peak','trial_counts','unit_ids','conditions'])
    units=pd.read_csv(resolve(cfg.source)/'units.csv')
    np.testing.assert_array_equal(units.id,ids)
    pairs=np.column_stack(np.triu_indices(len(ids),1));num_pairs=len(pairs)
    observed=np.full((2,4,num_pairs),np.nan);shared_count=np.zeros((2,4,num_pairs),int)
    pvalues=np.full((2,num_pairs),np.nan);eligible=np.zeros((2,4,len(ids)),bool)
    differences=np.full_like(observed,np.nan);interior=np.full_like(observed,np.nan)
    for event in range(2):
        lag_arrays=[]
        for c,n in enumerate(counts):
            # Exclude truncated edge windows; the remaining windows each contain five trials.
            values=latency[c,:,2:n-2,event]
            eligibility=np.isfinite(values).mean(1)>=coverage
            eligibility[eligibility] &= np.nanstd(values[eligibility],axis=1)>1e-6
            eligible[event,c]=eligibility
            chosen=np.flatnonzero(eligibility[pairs].all(1))
            lags=np.full((num_pairs,values.shape[1]),np.nan,dtype=np.float32)
            for first in range(0,len(chosen),128):
                selected=chosen[first:first+128]
                correlation,common=shifted_pair_correlations(values,pairs[selected],minimum_count)
                valid=np.isfinite(correlation).all(1)
                selected=selected[valid];correlation=correlation[valid]
                lags[selected]=correlation
                observed[event,c,selected]=correlation[:,0]
                shared_count[event,c,selected]=common[valid]
            usable=np.flatnonzero(np.isfinite(observed[event,c]))
            delta=np.diff(values,axis=1)
            without_boundary=np.where(boundary[c,:,2:n-2,event],np.nan,values)
            for first in range(0,len(usable),256):
                selected=usable[first:first+256]
                differences[event,c,selected]=zero_lag_correlations(delta,pairs[selected])
                interior[event,c,selected]=zero_lag_correlations(without_boundary,pairs[selected])
            lag_arrays.append(lags)
            print(f'{["Onset","Offset"][event]} {conditions[c]}: {len(usable)} eligible pairs',flush=True)
        k=np.isfinite(observed[event]).sum(0)
        usable=np.flatnonzero(k>=minimum_conditions)
        for first in range(0,len(usable),128):
            selected=usable[first:first+128]
            # Use the same float precision for the observed and surrogate statistic.
            current=[x[selected].astype(float) for x in lag_arrays]
            actual=np.nansum([x[:,0] for x in current],axis=0)
            pvalues[event,selected]=combined_shift_tail(current,actual,step)
        print(f'{["Onset","Offset"][event]}: tested {len(usable)} pairs across >= {minimum_conditions} conditions',flush=True)
    tested=np.isfinite(pvalues)
    q_bh=np.full_like(pvalues,np.nan);q_by=q_bh.copy()
    q_bh[tested]=false_discovery_control(pvalues[tested],method='bh')
    q_by[tested]=false_discovery_control(pvalues[tested],method='by')
    k=np.isfinite(observed).sum(1)
    mean_r=np.divide(np.nansum(observed,axis=1),k,out=np.full_like(pvalues,np.nan),where=k>=minimum_conditions)
    diff_n=np.isfinite(differences).sum(1);interior_n=np.isfinite(interior).sum(1)
    diff_r=np.divide(np.nansum(differences,axis=1),diff_n,out=np.full_like(pvalues,np.nan),where=diff_n>0)
    interior_r=np.divide(np.nansum(interior,axis=1),interior_n,out=np.full_like(pvalues,np.nan),where=interior_n>0)
    frames=[]
    for e,event in enumerate(['onset','offset']):
        selected=np.flatnonzero(tested[e])
        frame=pd.DataFrame(dict(event=event,unit_a=ids[pairs[selected,0]],unit_b=ids[pairs[selected,1]],
            mean_r=mean_r[e,selected],conditions=k[e,selected],p_shift=pvalues[e,selected],
            q_bh=q_bh[e,selected],q_by=q_by[e,selected],mean_difference_r=diff_r[e,selected],
            mean_interior_r=interior_r[e,selected]))
        for c,condition in enumerate(conditions):
            frame[f'r_{condition}']=observed[e,c,selected]
            frame[f'n_{condition}']=shared_count[e,c,selected]
        frames.append(frame)
    table=pd.concat(frames,ignore_index=True).sort_values(['q_by','q_bh','mean_r'],ascending=[True,True,False])
    table.to_csv(output/'pairwise_correlations.csv',index=False)
    np.savez_compressed(output/'pairwise_correlations.npz',pairs=pairs,unit_ids=ids,conditions=conditions,
        correlation=observed,mean_r=mean_r,p_shift=pvalues,q_bh=q_bh,q_by=q_by,
        shared_windows=shared_count,eligible_units=eligible,difference_r=differences,interior_r=interior)
    group_rows=[];network_rows=[];orders=[];group_ids=[]
    for e,event in enumerate(['onset','offset']):
        matrix=np.full((len(ids),len(ids)),np.nan)
        matrix[pairs[:,0],pairs[:,1]]=mean_r[e];matrix[pairs[:,1],pairs[:,0]]=mean_r[e]
        significant=(q_by[e]<.05)&(mean_r[e]>=.3)
        distance=np.full_like(matrix,2.)
        distance[pairs[significant,0],pairs[significant,1]]=1-mean_r[e,significant]
        distance[pairs[significant,1],pairs[significant,0]]=1-mean_r[e,significant]
        np.fill_diagonal(distance,0)
        tree=linkage(squareform(distance,checks=False),method='complete')
        graph=nx.Graph()
        graph.add_edges_from(pairs[significant].tolist())
        strong=[sorted(clique) for clique in nx.find_cliques(graph) if len(clique)>=3]
        strong.sort(key=lambda members:(-len(members),int(np.min(ids[members]))))
        ordered=[];labels=np.zeros(len(ids),int)
        for label,members in enumerate(strong,1):
            ordered.extend(u for u in members if u not in ordered)
            labels[members]=label
            for member in members:
                group_rows.append(dict(event=event,group=label,size=len(members),unit_id=ids[member],
                    region=units.ccf_acronym.iloc[member],cell_label=units.label.iloc[member]))
        network=nx.Graph()
        network.add_edges_from(pairs[(q_by[e]<.05)&(mean_r[e]>0)].tolist())
        components=sorted(nx.connected_components(network),key=lambda x:(-len(x),min(x)))
        for label,members in enumerate(components,1):
            for member in sorted(members):
                network_rows.append(dict(event=event,network=label,size=len(members),unit_id=ids[member],
                    region=units.ccf_acronym.iloc[member],cell_label=units.label.iloc[member]))
        ordered.extend(i for i in leaves_list(tree) if labels[i]==0)
        orders.append(np.asarray(ordered));group_ids.append(labels)
        tested_table=table[table.event.eq(event)]
        print(f'{event}: BY q<.05 {sum(q_by[e]<.05)} pairs; BH {sum(q_bh[e]<.05)}; '
              f'positive {sum((q_by[e]<.05)&(mean_r[e]>0))}; negative {sum((q_by[e]<.05)&(mean_r[e]<0))}; '
              f'fully connected groups >=3: {[len(members) for members in strong]}',flush=True)
        print(tested_table.head(8)[['unit_a','unit_b','mean_r','q_by','mean_difference_r','mean_interior_r']].to_string(index=False),flush=True)
    pd.DataFrame(group_rows,columns=['event','group','size','unit_id','region','cell_label']).to_csv(output/'neuron_groups.csv',index=False)
    pd.DataFrame(network_rows).to_csv(output/'neuron_networks.csv',index=False)
    plot_results(output,units,pairs,mean_r,q_by,orders,group_ids,latency,counts,conditions,table)
    plot_networks(output,units)
    (output/'methods.txt').write_text(
        f'Input: {root}/cache/peak_timing.npz\n'
        'Pearson correlation of peak-time trajectories, separately per choice/outcome and onset/offset. '
        'Only full five-trial windows are used (two truncated windows removed from each end). '
        f'A neuron requires >= {coverage:.0%} finite estimates and nonzero variance in a condition. '
        f'A pair requires >= {minimum_count} shared observations and defined correlations at every circular shift. '
        f'Test pairs eligible in >= {minimum_conditions} conditions, using the equally weighted mean condition r; '
        'condition mean differences cannot create this correlation. Missing estimates are never filled with zero.\n'
        'Null: independently circularly rotate one neuron relative to the other in each condition, shifting missingness too. '
        'All possible shifts including zero are included. Convolve condition-specific null distributions. '
        f'Correlation quantization step {step:g}; enlarge the two-sided tail by the maximum rounding error, '
        'giving a conservative bound on the exact discrete circular-shift probability. '
        'Correct jointly across all tested onset and offset pairs using both BH and BY; BY q<0.05 is the primary threshold. '
        'BY accommodates dependence among tests when individual p-values are valid. '
        'Circular phase exchangeability is an exploratory assumption: nonstationary drift, condition-dependent missingness, '
        'uneven elapsed trial spacing, and wrap-around limit formal significance. These are surrogate-supported associations, '
        'not evidence of direct connectivity or a validated biological cell class.\n'
        'Positive groups: maximal cliques at mean r>=0.3, allowing an edge only when BY q<0.05. '
        'Every pair within a reported group meets both criteria. Report groups with >=3 units. '
        'These groups are descriptive, data-derived and not independently tested. '
        'Networks are connected components of positive BY-significant edges; not all pairs in a network are significant. '
        'Sensitivity measures: mean within-condition correlations of first differences (>=20 shared differences), '
        'and of peak times excluding boundary maxima (>=20 shared observations). These have no new significance claims.\n'
        'Methods references: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html '
        'and https://pmc.ncbi.nlm.nih.gov/articles/PMC11398661/ (limitations of circular-shift tests for time series).\n')


def plot_results(output,units,pairs,mean_r,q_by,orders,group_ids,latency,counts,conditions,table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    n=len(units)
    matrix_orders=[]
    fig=plt.figure(figsize=(15,8));outer=fig.add_gridspec(1,2,left=.07,right=.94,bottom=.20,top=.82,wspace=.25)
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#ddd')
    for e,event in enumerate(['Onset','Offset']):
        matrix=np.full((n,n),np.nan)
        matrix[pairs[:,0],pairs[:,1]]=mean_r[e];matrix[pairs[:,1],pairs[:,0]]=mean_r[e]
        candidates=np.flatnonzero(np.isfinite(matrix).any(1))
        distance=1-np.nan_to_num(matrix[np.ix_(candidates,candidates)],nan=0)
        np.fill_diagonal(distance,0)
        leaves=candidates[leaves_list(linkage(squareform(distance,checks=False),method='average'))]
        grouped=[u for u in orders[e] if group_ids[e][u]>0]
        order=np.array(grouped+[u for u in leaves if u not in grouped])
        displayed=len(order)
        matrix_orders.extend(dict(event=event.lower(),rank=i+1,unit_id=units.id.iloc[u]) for i,u in enumerate(order))
        inner=outer[e].subgridspec(1,3,width_ratios=[.018,.018,1],wspace=.025)
        for j,(field,mapping,colors) in enumerate([
            ('ccf_acronym',{'CP':0,'ACB':1},['#c99419','#334b62']),
            ('label',{'D1':0,'D2':1,'Unlabeled':2},['#7b3294','#008837','#bdbdbd'])]):
            ax=fig.add_subplot(inner[j]);ax.imshow(units.iloc[order][field].map(mapping).to_numpy()[:,None],
                aspect='auto',cmap=ListedColormap(colors),vmin=-.5,vmax=len(colors)-.5,interpolation='nearest');ax.set_axis_off()
        ax=fig.add_subplot(inner[2]);matrix=np.full((n,n),np.nan)
        matrix[pairs[:,0],pairs[:,1]]=mean_r[e];matrix[pairs[:,1],pairs[:,0]]=mean_r[e]
        image=ax.imshow(matrix[np.ix_(order,order)],cmap=cmap,vmin=-.6,vmax=.6,interpolation='nearest',aspect='auto',extent=[.5,displayed+.5,displayed+.5,.5])
        ax.set(title=f'{event} · {displayed} assessed neurons',xlabel='Neuron rank',xticks=[1,50,100,150,displayed],yticks=[1,50,100,150,displayed]);ax.yaxis.tick_right()
        positions=group_ids[e][order]
        for g in np.unique(positions[positions>0]):
            rows=np.flatnonzero(positions==g);lo,hi=rows[0]+.5,rows[-1]+1.5
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((lo,lo),hi-lo,hi-lo,fill=False,edgecolor='#111',lw=1))
        ax.text(.5,-.12,f'{sum(q_by[e]<.05):,} pairs with BY q < 0.05',transform=ax.transAxes,ha='center',fontsize=11)
    fig.suptitle('December 10 · Correlated changes in neuronal peak timing',fontsize=20,y=.97)
    fig.text(.5,.91,'Mean within-condition Pearson r · onset and offset ordered separately · gray: insufficient data',ha='center',fontsize=11)
    fig.legend(handles=[Patch(facecolor=c,label=l) for l,c in [('CP','#c99419'),('ACB','#334b62'),('D1','#7b3294'),('D2','#008837'),('Unlabeled','#bdbdbd')]],loc='upper center',bbox_to_anchor=(.5,.88),ncol=5,frameon=False)
    cax=fig.add_axes([.32,.09,.36,.02]);fig.colorbar(image,cax=cax,orientation='horizontal',label='Opposite timing changes ← Pearson r → Shared timing changes')
    fig.text(.5,.015,'Boxes: groups where every pair has mean r ≥ 0.3 and BY q < 0.05 under the circular-shift reference.',ha='center',fontsize=10)
    fig.savefig(output/'pairwise_peak_timing_correlations.png',dpi=200,bbox_inches='tight');plt.close(fig)
    pd.DataFrame(matrix_orders).to_csv(output/'matrix_neuron_order.csv',index=False)
    # Prefer a pair significant in both alignments for a direct onset/offset comparison.
    common=table[table.q_by.lt(.05)].groupby(['unit_a','unit_b']).filter(lambda x: len(x)==2)
    best_common=None
    if not common.empty:
        best_common=common.groupby(['unit_a','unit_b']).mean_r.mean().idxmax()
    fig,axes=plt.subplots(2,4,figsize=(17,8),sharey=True)
    for e,event in enumerate(['Onset','Offset']):
        if best_common is not None:
            selected=np.flatnonzero(units.id.isin(best_common))
        else:
            top=table[table.event.eq(event.lower())].iloc[0]
            selected=np.flatnonzero(units.id.isin([top.unit_a,top.unit_b]))
        for c,condition in enumerate(conditions):
            for u in selected:
                axes[e,c].plot(np.arange(1,counts[c]+1),latency[c,u,:counts[c],e],lw=1,alpha=.8,label=f'Unit {units.id.iloc[u]}')
            axes[e,c].set(title=condition.replace('_',' · ').title(),ylim=(-.5,.5))
            axes[e,c].axhline(0,color='#bbb',lw=.7)
            if c==0:axes[e,c].set_ylabel(f'{event} peak time (s)')
            if e==1:axes[e,c].set_xlabel('Trial within condition')
        axes[e,0].legend(fontsize=8,loc='upper left',ncol=2)
    fig.suptitle('December 10 · Example neurons with correlated peak-timing trajectories',fontsize=18)
    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(output/'example_correlated_trajectories.png',dpi=180);plt.close(fig)


def plot_networks(output, units):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    table=pd.read_csv(output/'pairwise_correlations.csv')
    fig,axes=plt.subplots(1,2,figsize=(15,11))
    colors={'D1':'#7b3294','D2':'#008837','Unlabeled':'#bdbdbd'}
    for ax,event in zip(axes,['onset','offset']):
        selected=table[table.event.eq(event)&table.q_by.lt(.05)]
        graph=nx.Graph()
        for row in selected.itertuples():graph.add_edge(row.unit_a,row.unit_b,r=row.mean_r)
        components=sorted(nx.connected_components(graph),key=lambda x:(-len(x),min(x)))
        position={}
        for index,members in enumerate(components):
            center=np.array([2*(index%2),-2*(index//2)])
            radius=.68 if len(members)>2 else .38
            local=nx.circular_layout(sorted(members),scale=radius)
            position.update({u:point+center for u,point in local.items()})
        for a,b,data in graph.edges(data=True):
            positive=data['r']>0
            ax.plot([position[a][0],position[b][0]],[position[a][1],position[b][1]],
                    color='#2166ac' if positive else '#c65a22',lw=1+4*abs(data['r']),
                    ls='-' if positive else '--',alpha=.75,zorder=1)
        for unit in graph.nodes:
            record=units.set_index('id').loc[unit]
            region,label=record.ccf_acronym,record.label
            ax.scatter(*position[unit],s=440,c=colors[label],marker='o' if region=='ACB' else 's',
                       edgecolors='#555',linewidths=.6,zorder=2)
            ax.text(*position[unit],str(unit),ha='center',va='center',fontsize=9,
                    color='white' if label in ['D1','D2'] else 'black',zorder=3)
        ax.set_title(f'{event.title()} · {len(selected)} significant pairs',fontsize=15)
        ax.margins(.15);ax.set_aspect('equal');ax.axis('off')
    handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=c,label=l,markersize=9) for l,c in colors.items()]
    handles += [Line2D([0],[0],color='#2166ac',label='Positive correlation'),Line2D([0],[0],color='#c65a22',ls='--',label='Negative correlation')]
    fig.legend(handles=handles,loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.06))
    fig.suptitle('December 10 · Neuron pairs with shared or opposing timing changes',fontsize=19,y=.98)
    fig.text(.5,.925,'Edges: circular-shift reference, BY q < 0.05 · circles: ACB · squares: CP · node labels: unit IDs',ha='center',fontsize=11)
    fig.text(.5,.025,'Connected networks do not imply that every pair is correlated. Spatial layout is for readability, not anatomy.',ha='center',fontsize=10,color='#555')
    fig.tight_layout(rect=[0,.13,1,.90]);fig.savefig(output/'significant_pair_networks.png',dpi=200);plt.close(fig)
