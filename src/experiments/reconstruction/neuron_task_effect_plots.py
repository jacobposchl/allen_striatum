"""Visual checks of neuron task-effect reproducibility and population contrasts."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(output,metrics,summary,predicted,observed,populations,diagnostics,cfg):
    times=-.5+(np.arange(predicted.shape[-1])+.5)*.1
    fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    examples=[]
    for row,effect in enumerate(['choice','reward']):
        table=metrics.query('effect == @effect');valid=table.loc[table.eligible]
        axes[row,0].hist(table.split_cosine,bins=np.linspace(-1,1,31),alpha=.6,label='Full effect',color='#3b83ae')
        axes[row,0].hist(table.deviation_split_cosine,bins=np.linspace(-1,1,31),alpha=.6,label='Deviation from shared effect',color='#d58c37')
        axes[row,0].axvline(.5,color='.4',ls='--',lw=.8)
        axes[row,0].set(title=f'{effect.capitalize()} · stability across fitting blocks',xlabel='Median split-half cosine',ylabel='Neurons');axes[row,0].legend(frameon=False,fontsize=8)
        axes[row,1].hist(valid.observed_cosine,bins=np.linspace(-1,1,31),color='#328e79',alpha=.6,label='Latent-derived vs held-out observed')
        axes[row,1].hist(valid.matched_raw_test_cosine,bins=np.linspace(-1,1,31),color='#8967a8',alpha=.5,label='Matched direct spike fit vs held-out observed')
        axes[row,1].legend(frameon=False,fontsize=7)
        axes[row,1].axvline(0,color='.4',lw=.8)
        axes[row,1].set(title=f'{effect.capitalize()} · held-out observed agreement',xlabel='Predicted vs observed effect cosine',ylabel='Eligible neurons')
        axes[row,2].scatter(valid.deviation_split_cosine,valid.observed_cosine,s=9,alpha=.45,color='#426c96',linewidths=0)
        axes[row,2].axhline(0,color='.5',lw=.8);axes[row,2].axvline(.5,color='.5',ls='--',lw=.8)
        axes[row,2].set(xlabel='Neuron-deviation split stability',ylabel='Held-out observed agreement',title='Stable fitted effects vs observed validation',xlim=(-1,1),ylim=(-1,1))
        eligible=valid.copy()
        eligible['selection_score']=eligible.predicted_rms*np.maximum(eligible.deviation_split_cosine,0)
        selected=eligible.sort_values('selection_score',ascending=False).groupby('session',sort=False).head(1).head(6)
        examples.append(selected.assign(selection_basis='training stability × predicted RMS; max one per session'))
        fig2,grid=plt.subplots(2,3,figsize=(16,8),layout='constrained')
        for ax,item in zip(grid.flat,selected.itertuples()):
            i=int(item.neuron_index)
            ax.plot(times,observed[i,row],color='#257daa',lw=1.8,label='Observed, held-out adjusted effect')
            ax.plot(times,predicted[i,row],color='#dd8a33',lw=2,label='Predicted effect')
            ax.axhline(0,color='.5',lw=.7);ax.axvline(0,color='.6',lw=.7)
            ax.set(title=f'{item.session} U{item.unit_id} · {item.cell_type} · {item.region}\n'
                         f'Deviation stability {item.deviation_split_cosine:.2f} · observed cosine {item.observed_cosine:.2f}',
                   xlabel='Time from bout onset (s)',ylabel='Normalized response change')
            ax.spines[['top','right']].set_visible(False)
        handles,names=grid.flat[0].get_legend_handles_labels();fig2.legend(handles,names,loc='outside lower center',ncol=2,frameon=False)
        fig2.suptitle(('Right − left' if effect=='choice' else 'Reward − omission')+' · individual-neuron validation\n'
                      'Examples selected using fitting-block stability and predicted magnitude, not held-out agreement',fontsize=15)
        fig2.savefig(output/f'{effect}_neuron_examples.png',dpi=170);plt.close(fig2)
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Do neuron-specific task effects reproduce in held-out observed activity?',fontsize=16)
    fig.savefig(output/'neuron_effect_validation.png',dpi=170);plt.close(fig)
    pd.concat(examples).to_csv(output/'example_neurons.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for row,effect in enumerate(['choice','reward']):
        for col,comparison in enumerate(['D1 − D2','CP − ACB']):
            ax=axes[row,col];table=populations.query('effect == @effect and comparison == @comparison')
            for animal,group in table.query('source == "Observed"').groupby('animal'):
                group=group.sort_values('time_s')
                ax.plot(group.time_s,group.difference,alpha=.45,lw=1,label=f'Observed animal {animal}')
            for source,color,style in [('Observed','#206b9d','-'),('Predicted','#dc8735','--')]:
                mean=table.query('source == @source').groupby('time_s').difference.mean()
                ax.plot(mean.index,mean.values,color=color,ls=style,lw=2.5,label=f'{source}, equal-animal mean')
            ax.axhline(0,color='.4',lw=.8);ax.axvline(0,color='.6',lw=.7)
            ax.set(title=f'{effect.capitalize()} effect: {comparison} · {table.animal.nunique()} matched animals',
                   xlabel='Time from bout onset (s)',ylabel='Between-group effect difference\n(normalized response units)')
            ax.spines[['top','right']].set_visible(False)
            ax.legend(frameon=False,fontsize=7)
    fig.suptitle('Population comparisons: matched within session, then averaged within animal\n'
                 'D1/D2 matched by region; CP/ACB matched by cell type; thin lines show individual animals',fontsize=15)
    fig.savefig(output/'population_task_effects.png',dpi=170);plt.close(fig)
