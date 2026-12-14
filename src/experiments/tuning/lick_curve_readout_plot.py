"""Readout scores and observed versus reconstructed lag-correlation curves."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.lick_curve_readout import MODELS


def plot(output,table,metrics,y,predictions,lags):
    colors=['#777777','#d99424','#399b77','#287db3','#8c4ca1']
    names=['Usual neuron curve','Spike features only','Embedding only','Usual + spike features','Usual + both']
    displayed=['unit_mean','spike_only','embedding_only','spike_features','combined']
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,split,title in zip(axes,['fit','heldout'],['Fit to the same data','Held-out time periods']):
        for j,(model,color,label) in enumerate(zip(displayed,colors,names)):
            part=metrics.loc[metrics.evaluation.eq(split)&metrics.model.eq(model)].set_index('condition').loc[CONDITIONS]
            ax.bar(np.arange(4)+(j-2)*.16,part.shape_r2,width=.15,color=color,label=label)
        ax.axhline(0,color='black',lw=.7)
        ax.set(xticks=np.arange(4),xticklabels=['Left\nreward','Left\nomission','Right\nreward','Right\nomission'],
               title=title,ylabel='Curve-shape R² (per-curve mean removed)')
        ax.spines[['top','right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, frameon=False, ncol=3,
               loc='upper center', bbox_to_anchor=(.5,.91))
    fig.suptitle('Can learned neuron embeddings reconstruct lick lag-correlation curves?',fontsize=15)
    fig.tight_layout(rect=(0,.13,1,.79))
    fig.text(.07,.025,'Embedding-only and spike-only predict directly; “usual +” adds to the neuron’s training-derived mean curve. Shape R² removes constant offsets.\n'
             'Time blocks held out with overlapping windows purged. Fixed pretrained embeddings; same-session descriptive readout.',fontsize=10)
    fig.savefig(output/'lag_curve_readout_scores.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(13,13),sharex=True)
    examples=[]
    for c,condition in enumerate(CONDITIONS):
        indices=np.flatnonzero(table.condition.eq(condition)&np.isfinite(predictions['heldout_embedding']).all(1))
        actual=y[indices]-y[indices].mean(1,keepdims=True)
        emb=predictions['heldout_embedding_only'][indices];emb=emb-emb.mean(1,keepdims=True)
        base=predictions['heldout_spike_features'][indices];base=base-base.mean(1,keepdims=True)
        gain=((actual-base)**2).sum(1)-((actual-emb)**2).sum(1)
        order=np.argsort(gain)
        # Show a favorable, typical, and unfavorable case; no best-case-only selection.
        picks=[order[-1],order[len(order)//2],order[0]]
        for j,k in enumerate(picks):
            i=indices[k]; row=table.iloc[i];ax=axes[c,j]
            for values,color,label in [(y,'black','Observed'),(predictions['heldout_embedding_only'],'#287db3','Embedding only'),
                                        (predictions['heldout_spike_features'],'#d99424','Usual + spike features')]:
                ax.plot(lags,values[i],color=color,lw=1.8,label=label)
            ax.axhline(0,color='#aaaaaa',lw=.6);ax.axvline(0,color='#aaaaaa',lw=.6)
            ax.set_title(f'{["Largest benefit", "Median benefit", "Largest disadvantage"][j]}\nUnit {row.unit_id} · {row.center_min:g} min',fontsize=10)
            if j==0:ax.set_ylabel(condition.replace('_',' · ')+'\nAdjusted Pearson r')
            if c==3:ax.set_xlabel('Lag relative to licking (s)')
            examples.append(dict(condition=condition,unit_id=row.unit_id,center_min=row.center_min,
                                 category=['largest_benefit','median_benefit','largest_disadvantage'][j],
                                 shape_sse_gain_vs_spikes=gain[k]))
    axes[0,0].legend(fontsize=8,frameon=False)
    fig.suptitle('Observed and decoded local correlation curves · held-out predictions',fontsize=15)
    fig.tight_layout(rect=(0,.04,1,.95))
    fig.text(.07,.015,'Examples selected by embedding-versus-spike-feature improvement in curve shape; these are illustrative, not prevalence estimates.',fontsize=9)
    fig.savefig(output/'lag_curve_readout_examples.png',dpi=180);plt.close(fig)
    pd.DataFrame(examples).to_csv(output/'example_selection.csv',index=False)
