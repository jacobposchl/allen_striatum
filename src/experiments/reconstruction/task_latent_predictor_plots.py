"""Performance and decoded feature effects for the task-to-latent readout."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(output,metrics,unit_metrics,session_metrics,ablation,units,model,feature_scale,decoder,features):
    fig,axes=plt.subplots(1,3,figsize=(18,5.5),layout='constrained')
    axes[0].bar(['Neuron\nmean','Shared\neffects','Shared +\nneuron effects'],100*metrics.r2_vs_neuron_mean,color=['#a6aeb7','#3c88b5','#d78635'])
    axes[0].axhline(0,color='.4',lw=.8)
    axes[0].set(ylabel='Held-out error reduction vs neuron mean (%)',title='Task features → 256D joint latent')
    for name,color in [('Shared task effects','#3c88b5'),('Shared + neuron-specific','#d78635')]:
        selected=unit_metrics.query('model == @name')
        axes[1].hist(selected.r2_vs_neuron_mean,bins=np.linspace(-1,1,41),alpha=.5,color=color,label=name)
    axes[1].axvline(0,color='.4',lw=.8);axes[1].set(xlabel='Per-neuron held-out R² vs mean',ylabel='Neurons',title='Prediction varies across neurons')
    axes[1].legend(frameon=False,fontsize=8)
    axes[2].barh(ablation.removed_group,100*ablation.loss_in_r2,color='#328e79')
    axes[2].axvline(0,color='.4',lw=.8)
    axes[2].set(xlabel='Loss in held-out R² when group is removed (percentage points)',title='Contribution after accounting for other features')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Interpretable linear prediction · trial blocks held out across all neurons',fontsize=16)
    fig.savefig(output/'task_latent_prediction.png',dpi=170);plt.close(fig)
    effects=model['slopes'] @ decoder.T
    shared=model['shared'] @ decoder.T
    deltas=np.array([1,1,1,2,2,1,.2,.2,*feature_scale[8:]])/feature_scale
    effects*=deltas[None,:,None];shared*=deltas[:,None]
    names=['Right − left (average outcome)','Reward − omission (average choice)','Choice × reward interaction',
           'Previous right − left','Previous reward − omission','Previous response present',
           'Reward probability R−L: +0.2','Reward probability sum: +0.2',
           'Log bout duration: +1 SD','Log bout latency: +1 SD','Log ITI: +1 SD','Trial progress: +1 SD']
    times=-.5+(np.arange(decoder.shape[0])+.5)*.1
    fig,axes=plt.subplots(4,3,figsize=(17,13),layout='constrained')
    curves=[]
    for i,ax in enumerate(axes.flat):
        lo,mid,hi=np.quantile(effects[:,i],[.1,.5,.9],axis=0)
        ax.fill_between(times,lo,hi,color='#aebbc7',alpha=.4,label='10th–90th percentile across neurons')
        ax.plot(times,mid,color='#d78635',lw=1.5,label='Median neuron effect')
        ax.plot(times,shared[i],color='#2378b5',lw=1.7,label='Shared effect')
        ax.axhline(0,color='.4',lw=.6);ax.axvline(0,color='.6',lw=.6)
        ax.set(title=names[i],xlabel='Time from bout onset (s)',ylabel='Change in normalized response')
        ax.spines[['top','right']].set_visible(False)
        curves.append(pd.DataFrame(dict(feature=features[i],time_s=times,shared_effect=shared[i],neuron_median=mid,neuron_q10=lo,neuron_q90=hi)))
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    fig.suptitle('Task-feature coefficients projected through the final linear decoder\nConditional associations; coefficient variation is not a confidence interval',fontsize=16)
    fig.savefig(output/'decoded_task_feature_effects.png',dpi=170);plt.close(fig)
    pd.concat(curves).to_csv(output/'decoded_feature_effects.csv',index=False)
    strengths=np.sqrt(np.mean(effects**2,axis=-1))
    pd.concat([units.assign(feature=features[i],decoded_effect_rms=strengths[:,i]) for i in range(len(features))]).to_csv(output/'neuron_feature_effect_strengths.csv',index=False)
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    for name,color in [('Shared task effects','#3c88b5'),('Shared + neuron-specific','#d78635')]:
        table=session_metrics.query('model == @name')
        ax.plot(table.session,100*table.r2_vs_neuron_mean,marker='o',color=color,label=name)
    ax.axhline(0,color='.4',lw=.8);ax.legend(frameon=False)
    ax.set(ylabel='Held-out error reduction vs neuron mean (%)',title='Task prediction by session (held-out trials within known neurons)')
    plt.setp(ax.get_xticklabels(),rotation=35,ha='right')
    fig.savefig(output/'prediction_by_session.png',dpi=170);plt.close(fig)
