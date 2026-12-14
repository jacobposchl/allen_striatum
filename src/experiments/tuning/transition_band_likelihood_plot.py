"""Observed population bands versus independent transition predictions."""
import numpy as np


def plot(output, table, trials, top):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig,axes=plt.subplots(2,3,figsize=(19,10),sharex=True,sharey=True)
    for e,event in enumerate(['onset','offset']):
        for s,state in enumerate(['Before','Near','After']):
            ax=axes[e,s]
            part=table[(table.event==event)&(table.feature==state)].sort_values('trial_index')
            x=part.trial_index.to_numpy()
            mean=part.task_transition_expected_fraction.to_numpy()*100
            upper=part.task_transition_pointwise_upper95.to_numpy()*100
            ax.fill_between(x,mean,upper,color='#e5dac7',alpha=.9)
            ax.plot(x,mean,color='#c67c12',lw=1.2)
            ax.plot(x,part.observed_fraction*100,color='#303030',lw=.65)
            selected=part.task_transition_p_scan<=.05
            ax.scatter(x[selected],part.loc[selected,'observed_fraction']*100,s=18,color='#a80062',zorder=3)
            ax.set_title(f'Bout {event} · {state}',fontsize=14)
            ax.set_ylim(0,100)
            ax.spines[['top','right']].set_visible(False)
            if e==1:ax.set_xlabel('Original trial index')
            if s==0:ax.set_ylabel('Neurons in timing state (%)')
    fig.suptitle('December 10 · Are the vertical timing bands expected?',fontsize=22,y=.98)
    fig.text(.5,.937,'145 neurons · Individual-trial estimates · Expected counts use each neuron’s previous state and current choice/outcome',ha='center',fontsize=12)
    handles=[Line2D([],[],color='#303030',label='Observed'),Line2D([],[],color='#c67c12',label='Task + transition prediction'),
             Patch(color='#e5dac7',label='Prediction to pointwise 95th percentile'),
             Line2D([],[],color='#a80062',marker='o',linestyle='none',label='Scan-adjusted p ≤ 0.05')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.91),ncol=4,frameon=False)
    fig.subplots_adjust(left=.06,right=.985,top=.82,bottom=.10,hspace=.25,wspace=.1)
    fig.text(.5,.018,'Dots account for searching all trials, both events, three timing states and six directed changes. Probabilities are exploratory model references.',ha='center',fontsize=11)
    fig.savefig(output/'population_bands_vs_transition_prediction.png',dpi=180,facecolor='white')
    plt.close(fig)

    strongest=top.drop_duplicates(['event','feature']).head(6)
    fig,ax=plt.subplots(figsize=(12,7))
    y=np.arange(len(strongest))
    expected=strongest.task_transition_expected_fraction.to_numpy()*strongest.defined_neurons.to_numpy()
    ax.barh(y-.18,expected,height=.34,color='#d59a3a',label='Expected from task + transitions')
    ax.barh(y+.18,strongest['count'],height=.34,color='#a80062',label='Observed')
    ax.set_yticks(y,[f'Trial {r.trial_index} · {r.condition.replace("_"," ")}\nBout {r.event}: {r.feature}' for r in strongest.itertuples()])
    for i,row in enumerate(strongest.itertuples()):
        ax.text(max(row.count,expected[i])+1,i,f'{row.count}/{row.defined_neurons}\np={row.task_transition_p_scan:.2g}',va='center',fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Number of neurons')
    ax.set_xlim(0,145)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='lower right',frameon=False)
    ax.set_title('Examples of unexpectedly shared timing',fontsize=18,pad=18)
    fig.subplots_adjust(left=.32,right=.98,bottom=.12,top=.90)
    fig.text(.5,.025,'P-values include correction for the entire trial/state/transition scan; conditional-independence model assumed.',ha='center',fontsize=10)
    fig.savefig(output/'strongest_band_examples.png',dpi=180,facecolor='white')
    plt.close(fig)
