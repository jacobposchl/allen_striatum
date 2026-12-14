"""Visualize time-matched probability recurrence and adjusted block distances."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
import numpy as np


COLORS={.1:'#440154',.4:'#21918c',.7:'#fde725'}


def plot_results(summary,data,nulls,output,cfg):
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for ax,side in zip(axes,['left','right']):
        row=summary[summary.side.eq(side)&summary.representation.eq('behavior_adjusted')].iloc[0]
        null=nulls[nulls.side.eq(side)&nulls.representation.eq('behavior_adjusted')].effect.dropna()*100/row.different_distance
        observed=100*row.relative_reduction
        ax.hist(null,bins=35,color='#b7c6ce',label='Block-label shuffles\nwithin recording-time thirds')
        ax.axvline(0,color='#777',lw=1)
        ax.axvline(observed,color='#a52848',lw=2.5,label=f'Observed: {observed:+.1f}%')
        ax.set(title=f'{side.capitalize()} choice · {int(row.blocks)} blocks\nExploratory p = {row.permutation_p:.3f}',
               xlabel='Same-probability distance reduction (%)',ylabel='Shuffles')
        ax.legend(frameon=False,fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Does the representation recur when reward probability returns?\nOutcome/duration adjusted · Distant block pairs matched for recording time',fontsize=14)
    fig.savefig(output/'probability_recurrence_test.png',dpi=int(cfg.dpi));plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,6.5))
    maximum=max(np.max(d['matrices']['behavior_adjusted']) for d in data)
    for ax,entry in zip(axes,data):
        blocks=entry['blocks'];n=len(blocks)
        im=ax.imshow(entry['matrices']['behavior_adjusted'],vmin=0,vmax=maximum,cmap='viridis',interpolation='nearest')
        ticks=np.arange(n)
        labels=[f'{t:.0f}' for t in blocks.minute]
        ax.set(xticks=ticks,xticklabels=labels,yticks=ticks,yticklabels=labels,
               xlabel='Block center (recording min)',ylabel='Block center (recording min)',title=entry['side'].capitalize()+' choice',aspect='equal')
        strip=np.array([to_rgba(COLORS[round(p,1)]) for p in blocks.probability])
        top=ax.inset_axes([0,1.01,1,.025]);top.imshow(strip[None],aspect='auto');top.set_axis_off()
        left=ax.inset_axes([-.045,0,.025,1]);left.imshow(strip[:,None],aspect='auto');left.set_axis_off()
        ax.tick_params(labelsize=9)
        ax.tick_params(axis='y',pad=20)
    fig.subplots_adjust(left=.07,right=.87,bottom=.13,top=.78,wspace=.35)
    cax=fig.add_axes([.9,.19,.018,.51])
    fig.colorbar(im,cax=cax,label='Adjusted representation distance · lower = more similar')
    handles=[Line2D([],[],marker='s',linestyle='',color=c,label=f'{p:g}') for p,c in COLORS.items()]
    fig.legend(handles=handles,title='Chosen-spout reward probability',loc='upper center',bbox_to_anchor=(.5,.89),ncol=3,frameon=False)
    fig.suptitle('December 10 · Recurrence across probability blocks\nSame CP neurons · Adjusted for outcome and bout duration',fontsize=15,y=.98)
    fig.savefig(output/'adjusted_block_similarity.png',dpi=int(cfg.dpi));plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained',sharey=True)
    for ax,side in zip(axes,['left','right']):
        rows=summary[summary.side.eq(side)].set_index('representation')
        for index,name in enumerate(['raw','behavior_adjusted']):
            row=rows.loc[name]
            ax.plot([index-.15,index+.15],[row.different_distance,row.same_distance],color='#555',lw=1)
            ax.scatter(index-.15,row.different_distance,color='#888',s=65,label='Different probability' if index==0 else None)
            ax.scatter(index+.15,row.same_distance,color='#a52848',s=65,label='Same probability' if index==0 else None)
        ax.set(xticks=[0,1],xticklabels=['Original representation','Outcome/duration adjusted'],
               title=side.capitalize()+' choice',ylabel='Mean matched block distance')
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Same versus different probability · Time-matched distant blocks',fontsize=14)
    fig.savefig(output/'matched_probability_distances.png',dpi=int(cfg.dpi));plt.close(fig)
