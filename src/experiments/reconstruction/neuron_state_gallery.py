"""Standalone browser packaging and a static preview of neuron states."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


COLORS = ['#0072b2','#e69f00','#009e73','#cc79a7','#d55e00','#56b4e9','#7b3294','#8c6d31','#626262','#e7298a']


def trial_average(counts, conditions, width=5):
    averaged=np.empty_like(counts,dtype=float)
    conditions=np.asarray(conditions)
    for condition in np.unique(conditions):
        indices=np.flatnonzero(conditions==condition)
        averaged[indices]=pd.DataFrame(counts[indices]).rolling(width,center=True,min_periods=1).mean().to_numpy()
    return averaged


def write_gallery(output, neurons, trials, cfg):
    template=Path(__file__).with_suffix('.html').read_text()
    data=json.dumps(dict(neurons=neurons,trials=trials,average=cfg.default_trial_average,colors=COLORS),separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    (output/'index.html').write_text(template.replace('__DATA__',data))


def preview(output, unit, trials, counts, similarity, labels, cfg, model_label='', similarity_limits=None, metric='cosine'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    averaged=trial_average(counts,trials.condition,cfg.default_trial_average)
    fig=plt.figure(figsize=(13,10),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[3,1.25])
    activity, matrix=fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])
    rate=activity.imshow(np.log1p(averaged),aspect='auto',cmap='Reds',interpolation='nearest',extent=(-.5,3,len(trials)+.5,.5))
    activity.axvline(0,color='#009e73',lw=1)
    activity.set(title='Observed activity',xlabel='Time from lick-bout onset (s)',ylabel='Trials · chronological')
    from matplotlib.ticker import MaxNLocator
    bar=fig.colorbar(rate,ax=activity,location='bottom',label='Average spikes / 100-ms bin (log colors)',shrink=.8)
    tick_values=MaxNLocator(nbins=5).tick_values(0,max(1,averaged.max()))
    tick_values=tick_values[(tick_values>=0)&(tick_values<=max(1,averaged.max()))]
    bar.set_ticks(np.log1p(tick_values),labels=[f'{value:g}' for value in tick_values])
    limits={} if similarity_limits is None else dict(vmin=similarity_limits[0],vmax=similarity_limits[1])
    distance_view=metric=='euclidean'
    sim=matrix.imshow(similarity,aspect='auto',cmap='viridis_r' if distance_view else 'viridis',interpolation='nearest',extent=(.5,len(trials)+.5,len(trials)+.5,.5),**limits)
    matrix.set(title='Joint-latent Euclidean distance' if distance_view else 'Joint-latent cosine similarity',xlabel='Trials · chronological')
    fig.colorbar(sim,ax=matrix,location='bottom',label='Euclidean distance · lower = more similar' if distance_view else 'Cosine similarity',shrink=.8)
    starts=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1,len(labels)]
    for start,stop in zip(starts[:-1],starts[1:]):
        color=COLORS[labels[start]-1]
        activity.axhline(start+.5,color=color,lw=.55,alpha=.7)
        from matplotlib.patches import Rectangle
        matrix.add_patch(Rectangle((start+.5,start+.5),stop-start,stop-start,fill=False,ec=color,lw=.8))
    for ax in [activity,matrix]:
        ticks=np.linspace(0,len(trials)-1,5).round().astype(int)
        ax.set_yticks(ticks+1,labels=(trials.stored_trial_index.to_numpy()[ticks]+1))
        ax.tick_params(axis='y',pad=22)
        strip=ax.inset_axes([-.035,0,.015,1])
        strip.imshow(labels[:,None]-1,aspect='auto',interpolation='nearest',cmap=ListedColormap(COLORS),vmin=0,vmax=9)
        strip.set_axis_off()
    matrix.set_xticks(ticks+1,labels=(trials.stored_trial_index.to_numpy()[ticks]+1))
    curves=fig.add_subplot(grid[1,:])
    for label in np.unique(labels):
        keep=labels==label
        curves.plot(-.45+.1*np.arange(35),counts[keep].mean(0),color=COLORS[label-1],label=f'State {label} · {keep.sum()} trials')
    curves.axvline(0,color='#009e73',lw=1)
    curves.set(title='State-averaged observed responses',xlabel='Time from lick-bout onset (s)',ylabel='Average spikes / 100-ms bin')
    curves.legend(frameon=False,ncol=min(5,len(np.unique(labels))))
    model_suffix=f' · {model_label}' if model_label else ''
    neighbor_note=f'\nLatents: anchor + {cfg.latent_neighbors} nearest neighbors · {metric}' if cfg.get('latent_neighbors',0) else ''
    fig.suptitle(f'December 10 · Unit {int(unit.id)} · {unit.ccf_acronym} · {unit.label}{model_suffix}\n{len(np.unique(labels))} candidate states · {cfg.default_trial_average}-trial display average{neighbor_note}',fontsize=16)
    fig.savefig(output/f'unit_{int(unit.id)}_preview.png',dpi=cfg.dpi)
    plt.close(fig)
