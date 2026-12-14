"""Cross-validated decoder performance and paired improvement intervals."""
import numpy as np


def plot(output,summary,predictions,folds,cv_description='Four forward test blocks · Earlier training trials only'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    primary=summary[summary.setting=='primary']
    fig,axes=plt.subplots(1,2,figsize=(17,6))
    history=primary[primary.target=='reward_history'].set_index('model')
    chosen=['neural','neural_changes','behavior','combined_changes','last_reward_control','last_reward_plus_clusters']
    display=['Clusters','Clusters\n+ changes','Current\ncontext','Context + clusters\n+ changes','Context + last\nchoice/reward','Same control\n+ clusters\n+ changes']
    values=history.loc[chosen,'r2'].to_numpy()
    axes[0].bar(np.arange(len(chosen)),values,color=['#7b65a8','#947dbd','#888888','#2678ae','#c9a765','#48a0b0'])
    for i,value in enumerate(values):axes[0].text(i,value+.008,f'{value:.3f}',ha='center',fontsize=10)
    axes[0].set(xticks=np.arange(len(chosen)),xticklabels=display,ylim=(min(0,values.min()-.03),max(.34,values.max()+.08)),
                ylabel='Held-out R² · higher is better',title=f'Recent reward history · {int(history.test_trials.iloc[0])} trials')
    choice=primary[primary.target=='next_choice'].set_index('model')
    chosen=['behavior','coverage_control','combined','combined_changes']
    display=['Behavior','Behavior +\ncoverage','Behavior +\nclusters','Behavior + clusters\n+ changes']
    values=choice.loc[chosen,'log_loss'].to_numpy()
    axes[1].bar(np.arange(len(chosen)),values,color=['#888888','#c9a765','#2678ae','#48a0b0'])
    for i,value in enumerate(values):axes[1].text(i,value+.009,f'{value:.3f}',ha='center',fontsize=10)
    axes[1].set(xticks=np.arange(len(chosen)),xticklabels=display,ylim=(0,.65),
                ylabel='Held-out log loss · lower is better',title=f'Next choice · {int(choice.test_trials.iloc[0])} trials')
    for ax in axes:
        ax.tick_params(axis='x',labelsize=8)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Cluster-frequency decoding results',fontsize=21,y=.98)
    fig.text(.5,.91,cv_description+' · Training-only clusters',ha='center',fontsize=12)
    fig.subplots_adjust(left=.06,right=.985,top=.81,bottom=.23,wspace=.22)
    fig.text(.5,.045,'Changes = differences from the previous trial · Coverage = undefined-peak fractions · Fixed primary regularization',ha='center',fontsize=11)
    fig.savefig(output/'cluster_frequency_decoding_overview.png',dpi=180,facecolor='white')
    plt.close(fig)

    names=['training_mean','behavior','coverage_control','neural','combined','combined_changes']
    labels=['Training\nmean','Behavior /\ncontext','Behavior +\ncoverage','Cluster\nfrequencies','Behavior +\nclusters','Behavior + clusters\n+ changes']
    colors=['#cccccc','#777777','#c9a765','#7b65a8','#2678ae','#48a0b0']
    fig,axes=plt.subplots(2,2,figsize=(17,11),gridspec_kw={'width_ratios':[1.25,1]})
    for row,target in enumerate(['reward_history','next_choice']):
        part=summary[(summary.setting=='primary')&(summary.target==target)].set_index('model').loc[names]
        metric='mse' if target=='reward_history' else 'log_loss'
        metric_label='Held-out mean squared error' if target=='reward_history' else 'Held-out log loss'
        title='Previous five-trial reward fraction' if target=='reward_history' else 'Immediately next left/right choice'
        ax=axes[row,0]
        values=part[metric].to_numpy()
        ax.bar(np.arange(len(names)),values,color=colors)
        for i,value in enumerate(values):ax.text(i,value+max(values)*.025,f'{value:.4f}',ha='center',fontsize=10)
        ax.set(xticks=np.arange(len(names)),xticklabels=labels,ylabel=metric_label+' · lower is better',
               ylim=(0,max(values)*1.19),title=f'{title}\n{int(part.test_trials.iloc[0])} held-out trials')
        ax.tick_params(axis='x',labelsize=9)
        ax=axes[row,1]
        compare=['coverage_control','neural','combined','combined_changes']
        display=['Behavior + coverage','Cluster frequencies only','Behavior + clusters','Behavior + clusters + changes']
        for i,model in enumerate(compare):
            r=part.loc[model]
            color='#078345' if r.gain_ci_low>0 else '#b33b32' if r.gain_ci_high<0 else '#52616b'
            ax.plot([r.gain_ci_low,r.gain_ci_high],[i,i],color=color,lw=2)
            ax.scatter(r.loss_gain_vs_behavior,i,color=color,s=45,zorder=3)
        ax.axvline(0,color='#555',linestyle='--',lw=1)
        ax.set(yticks=range(len(compare)),yticklabels=display,
               xlabel=f'Reduction in {"MSE" if target=="reward_history" else "log loss"} versus behavior/context',
               title='Does the neural representation add information?')
        ax.invert_yaxis()
        ax.text(.5,-.24,'← Worse                         Better →',transform=ax.transAxes,ha='center',fontsize=10)
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Can cluster phase frequencies predict behavior?',fontsize=22,y=.98)
    fig.text(.5,.925,cv_description+' · Clustering and preprocessing refitted within every fold',ha='center',fontsize=12)
    fig.subplots_adjust(left=.065,right=.98,top=.84,bottom=.12,hspace=.60,wspace=.46)
    fig.text(.5,.025,'Primary fixed regularization · Bars: held-out performance · Intervals: paired 95% moving-block bootstrap · Coverage = undefined-peak fractions',ha='center',fontsize=11)
    fig.savefig(output/'cluster_frequency_decoding_performance.png',dpi=180,facecolor='white')
    plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(17,8))
    for row,target in enumerate(['reward_history','next_choice']):
        part=predictions[(predictions.setting=='primary')&(predictions.target==target)]
        base=part[part.model=='behavior'].sort_values('trial_index')
        combined=part[part.model=='combined'].sort_values('trial_index')
        ax=axes[row]
        if target=='reward_history':
            ax.plot(base.trial_index,base.observed,color='#bbbbbb',lw=.9,label='Observed reward history')
        else:
            ax.scatter(base.trial_index,base.observed,s=6,color='#bbbbbb',label='Observed next choice',alpha=.7)
        ax.plot(base.trial_index,base.prediction,color='#555555',lw=1,label='Behavior/context prediction')
        ax.plot(combined.trial_index,combined.prediction,color='#2678ae',lw=1,label='Behavior + clusters')
        for fold,rows in base.groupby('fold'):
            ax.axvline(rows.trial_index.min(),color='#999',ls=':',lw=1)
            ax.text(rows.trial_index.mean(),1.04,f'Test block {fold}',ha='center',fontsize=10)
        ax.set(ylim=(-.05,1.13),xlabel='Current trial index',
               ylabel='Previous five-trial reward fraction' if target=='reward_history' else 'Probability next choice is right')
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,loc='lower left',ncol=3,fontsize=9)
    fig.suptitle('Predictions on held-out trials',fontsize=20)
    fig.tight_layout(rect=[0,0,1,.94])
    fig.savefig(output/'held_out_prediction_traces.png',dpi=180,facecolor='white')
    plt.close(fig)
