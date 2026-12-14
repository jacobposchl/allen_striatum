"""Individual observed/decoded neighbor curves and matched-control summaries."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def normalized(values):
    scale=np.std(values)
    return (values-np.mean(values))/scale if scale>1e-12 else np.full_like(values,np.nan)


def plot_examples(metadata,curves,output,cfg):
    for example,frame in metadata.groupby('example',sort=True):
        anchor=frame.iloc[0]
        anchor_curve=curves[curves.example.eq(example)&curves['rank'].eq(0)]
        reference=normalized(anchor_curve.decoded_normalized.to_numpy())
        fig,axes=plt.subplots(3,4,figsize=(15,10),sharex=True,sharey=True,layout='constrained')
        same=int(frame.iloc[1:].same_neuron.sum())
        for ax,row in zip(axes.flat,frame.itertuples(index=False)):
            curve=curves[curves.example.eq(example)&curves['rank'].eq(row.rank)]
            obs=normalized(curve.observed_count.to_numpy())
            pred=normalized(curve.decoded_normalized.to_numpy())
            ax.step(curve.time_s,obs,where='mid',color='#888888',lw=1.1,alpha=.8)
            ax.plot(curve.time_s,pred,color='#237e9a',lw=1.9)
            if row.rank:
                ax.plot(curve.time_s,reference,color='black',ls='--',lw=1.1,alpha=.85)
            ax.axvline(0,color='#368e41',lw=.8,alpha=.7)
            ax.axvline(row.bout_duration_s,color='#9853ae',lw=.8,alpha=.7)
            ax.axhline(0,color='#ccc',lw=.6)
            role='Anchor' if row.rank==0 else f'#{row.rank} · '+('same neuron' if row.same_neuron else 'different neuron')
            kind=row.condition.replace('_',' · ').title()
            score='undefined' if not np.isfinite(row.observed_shape_r) else f'{row.observed_shape_r:.2f}'
            detail=f'{row.spikes} spikes · observed r={score}' if row.rank else f'{row.spikes} spikes · {row.mean_hz:.2f} Hz'
            ax.set_title(f'{role} · Unit {row.unit_id}\nTrial {row.trial_index+1} · {kind}\n{detail}',fontsize=9.5,
                color='black' if row.rank==0 else '#246d9c' if row.same_neuron else '#b36124')
            if not np.isfinite(obs).any():
                ax.text(.5,.10,'No observed shape (flat curve)',ha='center',transform=ax.transAxes,fontsize=8,color='#666')
            ax.set_xlim(-.5,3)
            ax.set_xticks([0,1,2,3])
            ax.spines[['top','right']].set_visible(False)
        legend=axes.flat[-1];legend.set_axis_off()
        handles=[Line2D([],[],color='#888',lw=1.5,label='Observed (single trial)'),
                 Line2D([],[],color='#237e9a',lw=2,label='Reconstructed'),
                 Line2D([],[],color='black',ls='--',lw=1.3,label='Anchor reconstruction'),
                 Line2D([],[],color='#368e41',lw=1,label='Bout onset'),
                 Line2D([],[],color='#9853ae',lw=1,label='This trial’s bout offset')]
        legend.legend(handles=handles,loc='upper left',frameon=False,fontsize=10)
        legend.text(.05,.22,'Each curve centered and scaled\nindependently to compare shape.\n100-ms bins · No smoothing',transform=legend.transAxes,fontsize=10)
        fig.supxlabel('Time from lick-bout onset (s)',fontsize=12)
        fig.supylabel('Response shape (within-curve z-score)',fontsize=12)
        selection='10 nearest different-neuron / different-trial points' if anchor.neighborhood=='different_neuron_and_trial' else '10 nearest points in the full joint representation'
        fig.suptitle(f'December 10 · {anchor.rate_group.capitalize()} firing · {same}/10 neighbors are the same neuron\n'
            f'Anchor: Unit {anchor.unit_id} · {anchor.region} · {anchor.cell_type} · Trial {anchor.trial_index+1} · '
            f'{selection}',fontsize=14)
        path=output/f'example_{example}_{anchor.rate_group}_{anchor.neighborhood}.png'
        fig.savefig(path,dpi=int(cfg.dpi));plt.close(fig)
        print(path.resolve(),flush=True)


def plot_summary(summary,output,cfg):
    fig,axes=plt.subplots(3,2,figsize=(11,10),sharey=True,layout='constrained')
    metrics=['observed_full','observed_anchor_hidden','reconstructed']
    for row,rate in enumerate(['low','medium','high']):
        for col,kind in enumerate(['same','different']):
            ax=axes[row,col]
            selected=summary[summary.rate_group.eq(rate)&summary.neighborhood.eq(kind)].set_index('metric').reindex(metrics)
            x=np.arange(3)
            ax.bar(x-.18,selected.median_nearest_r,width=.34,color='#237e9a',label='Nearest neighbors')
            ax.bar(x+.18,selected.median_control_r,width=.34,color='#bdbdbd',label='Matched controls')
            for i,n in enumerate(selected.anchors):
                if np.isfinite(n):ax.text(i,-.13,f'n={int(n)}',ha='center',fontsize=9)
            title='Mostly same neuron' if kind=='same' else 'Mostly different neurons'
            ax.set(title=f'{rate.capitalize()} firing · {title}',ylabel='Median anchor-wise shape r',ylim=(-.18,1.05),
                xticks=x,xticklabels=['Observed','Observed:\nanchor hidden bins','Reconstructed'])
            ax.axhline(0,color='#888',lw=.7)
            ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.suptitle('Does nearby in joint space mean similar response shape?\nHeld-out anchors · Controls match identity relation, trial type, activity range, region and time-gap range',fontsize=14)
    fig.savefig(output/'neighbor_shape_summary.png',dpi=int(cfg.dpi));plt.close(fig)
