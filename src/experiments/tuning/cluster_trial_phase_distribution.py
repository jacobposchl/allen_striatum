"""Per-trial timing-state composition within fixed exploratory neuron clusters."""
from pathlib import Path

import numpy as np
import pandas as pd


def run(source):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    source=Path(source)
    output=source/'trial_phase_distributions'
    output.mkdir(exist_ok=True)
    clusters=pd.read_csv(source/'neuron_clusters.csv').set_index('id')
    trials=pd.read_csv(source/'trial_key.csv')
    ids=trials.trial_index.to_numpy()
    if not trials.trial_index.is_unique or not trials.trial_index.is_monotonic_increasing:
        raise ValueError('Expected unique chronological source trials.')
    groups=sorted(clusters.loc[clusters.cluster>0,'cluster'].unique())
    events=['onset','offset']
    names=['Before','Near','After','Undefined']
    state_codes=['B','N','A','?']
    colors=['#2874ac','#36bd27','#d7524d','#bdbdbd']
    conditions=['left_reward','right_reward','left_omission','right_omission']
    condition_colors=['#cc79a7','#7560bc','#e69f00','#24957c']
    fractions={};records=[]
    for event in events:
        states=pd.read_csv(source/f'{event}_state_sequences.csv',index_col='unit_id',dtype=str)
        states.index=states.index.astype(int)
        np.testing.assert_array_equal(states.columns.astype(int),ids)
        if not set(np.unique(states.to_numpy())).issubset(state_codes):
            raise ValueError('Unexpected state code in saved sequences.')
        for group in groups:
            members=clusters.index[clusters.cluster==group]
            data=states.loc[members].to_numpy()
            counts=np.stack([(data==code).sum(axis=0) for code in state_codes])
            np.testing.assert_array_equal(counts.sum(axis=0),np.full(len(trials),len(members)))
            fractions[event,group]=counts/len(members)*100
            for i,trial in enumerate(trials.itertuples()):
                for k,name in enumerate(names):
                    records.append(dict(event=event,cluster=group,trial_index=trial.trial_index,
                                        minute=trial.onset_s/60,condition=trial.condition,state=name,
                                        neurons=int(counts[k,i]),cluster_size=len(members),
                                        fraction=counts[k,i]/len(members)))
    pd.DataFrame(records).to_csv(output/'cluster_phase_distribution_by_trial.csv',index=False)

    # Keep original trial positions, so missing trials are blank rather than bridged.
    first,last=int(ids.min()),int(ids.max())
    edges=np.arange(first-.5,last+1.5)
    columns=ids-first
    fig=plt.figure(figsize=(23,13))
    layout=fig.add_gridspec(len(groups)+1,2,height_ratios=[.07]+[1]*len(groups),
                            left=.055,right=.985,bottom=.095,top=.80,hspace=.19,wspace=.08)
    choice_image=np.full((1,last-first+1),np.nan)
    choice_image[0,columns]=[conditions.index(value) for value in trials.condition]
    cmap=ListedColormap(condition_colors)
    cmap.set_bad('white')
    for e,event in enumerate(events):
        bar=fig.add_subplot(layout[0,e])
        bar.imshow(choice_image,aspect='auto',interpolation='nearest',cmap=cmap,vmin=-.5,vmax=3.5,
                   extent=[first-.5,last+.5,0,1])
        bar.set_axis_off()
        bar.set_title(f'Bout {event}',fontsize=19,pad=12)
        for row,group in enumerate(groups,start=1):
            ax=fig.add_subplot(layout[row,e])
            values=np.full((4,last-first+1),np.nan)
            values[:,columns]=fractions[event,group]
            cumulative=np.cumsum(values,axis=0)
            bottom=np.zeros(values.shape[1])
            for k,color in enumerate(colors):
                upper=cumulative[k]
                ax.stairs(upper,edges,baseline=bottom,fill=True,color=color,lw=0)
                bottom=upper
            count=int((clusters.cluster==group).sum())
            ax.set(xlim=(first-.5,last+.5),ylim=(0,100),yticks=[0,25,50,75,100],
                   xticks=[0,100,200,300,400,500])
            ax.set_title(f'C{group} · {count} neurons',loc='left',fontsize=12,pad=4)
            if e==0:ax.set_ylabel('Cluster members (%)',fontsize=12)
            else:ax.tick_params(labelleft=False)
            if row==len(groups):ax.set_xlabel('Original trial index · chronological order',fontsize=12)
            else:ax.tick_params(labelbottom=False)
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Timing-state distribution within each cluster, trial by trial',fontsize=23,y=.98)
    fig.text(.52,.943,'Fixed cluster membership · Each trial column sums to 100% · Individual-trial estimates; no averaging across trials',ha='center',fontsize=13)
    labels=['Before (< −100 ms)','Near (±100 ms)','After (> +100 ms)','Undefined peak']
    fig.legend(handles=[Patch(color=color,label=label) for color,label in zip(colors,labels)],
               loc='upper center',bbox_to_anchor=(.52,.923),ncol=4,frameon=False,fontsize=12)
    fig.legend(handles=[Patch(color=color,label=name.replace('_',' · ').title()) for color,name in zip(condition_colors,conditions)],
               loc='upper center',bbox_to_anchor=(.52,.884),ncol=4,frameon=False,fontsize=11)
    fig.text(.52,.024,'Colored band thickness = percentage of cluster neurons in that phase. Gray retains undefined peaks; white gaps are excluded trials.',ha='center',fontsize=12)
    fig.savefig(output/'cluster_phase_distribution_across_trials.png',dpi=200,facecolor='white')
    plt.close(fig)
    (output/'methods.txt').write_text(
        'Reuse saved single-trial onset and offset states and fixed exploratory cluster assignments. '
        'C1=30, C2=76, C3=39 neurons; the other 173 neurons remain unassigned and are not included. '
        'For each event, original trial, and cluster, count B/N/A/? states and divide by the full '
        'cluster size. Categories sum to 100% including undefined peaks. Before < -100 ms, near '
        'within ±100 ms, after >100 ms, within the existing ±0.5 s peak search. '
        'No additional temporal or across-trial smoothing. Source states retain the original '
        '100 ms bins and 100 ms temporal Gaussian smoothing. Display uses zero-based original '
        'trial indices; missing source trials stay blank. The top strip shows current choice/outcome. '
        'Cluster membership is fixed, so this displays varying phase composition within clusters, '
        'not changing neuron cluster assignments.\n')
    print(f'Validated {len(trials)} trials × {len(groups)} clusters × {len(events)} events; all compositions sum to 100%.')
    print(output/'cluster_phase_distribution_across_trials.png')
