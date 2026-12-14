"""Population state occupancy, individual associations, and agreement matrices."""
import numpy as np

STATE_COLORS=['#2874ac','#36bd27','#d7524d','#bdbdbd']
CONDITIONS=['left_reward','right_reward','left_omission','right_omission']
CONDITION_COLORS=['#cc79a7','#7560bc','#e69f00','#24957c']


def plot_population(output,trials,occupancy,changes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    source_ids=trials.trial_index.to_numpy()
    x=np.arange(source_ids.min(),source_ids.max()+1)
    positions=source_ids-x[0]
    fig=plt.figure(figsize=(17,10))
    grid=fig.add_gridspec(3,2,height_ratios=[.06,1,1],left=.075,right=.985,bottom=.11,top=.82,hspace=.16,wspace=.16)
    condition=np.full((1,len(x)),np.nan)
    condition[0,positions]=[CONDITIONS.index(c) for c in trials.condition]
    for e,event in enumerate(['onset','offset']):
        bar=fig.add_subplot(grid[0,e])
        cmap=ListedColormap(CONDITION_COLORS);cmap.set_bad('white')
        bar.imshow(condition,cmap=cmap,vmin=-.5,vmax=3.5,aspect='auto',interpolation='nearest',extent=[x[0]-.5,x[-1]+.5,0,1])
        bar.set_title(f'Bout {event}',fontsize=17,pad=12)
        bar.set_axis_off()
        ax=fig.add_subplot(grid[1,e])
        values=np.full((len(x),4),np.nan);values[positions]=occupancy[:,e]*100
        ax.stackplot(x,values.T,colors=STATE_COLORS,lw=0)
        ax.set(xlim=(x[0],x[-1]),ylim=(0,100),ylabel='All neurons (%)')
        ax.tick_params(axis='x',labelbottom=False)
        ax.spines[['top','right']].set_visible(False)
        ax=fig.add_subplot(grid[2,e])
        values=np.full((len(x),3),np.nan);values[positions[1:]]=changes[:,e]*100
        for k,color in enumerate(STATE_COLORS[:3]):
            ax.plot(x,values[:,k],color=color,lw=.9,alpha=.85)
        ax.axhline(0,color='#555',lw=.7)
        ax.set(xlim=(x[0],x[-1]),ylim=(-75,75),xlabel='Original trial index',ylabel='Change from previous trial\n(percentage points)')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Population timing states and trial-to-trial changes',fontsize=22,y=.98)
    fig.text(.5,.942,'318 neurons · Individual trials · State thresholds: before −100 ms / within ±100 ms / after +100 ms',ha='center',fontsize=12)
    handles=[Patch(color=c,label=s) for c,s in zip(STATE_COLORS,['Before','Near','After','Undefined'])]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.923),ncol=4,frameon=False)
    fig.legend(handles=[Patch(color=c,label=s.replace('_',' · ').title()) for c,s in zip(CONDITION_COLORS,CONDITIONS)],
               loc='lower center',bbox_to_anchor=(.5,.045),ncol=4,frameon=False)
    fig.text(.5,.02,'Top: fixed denominator of 318 neurons. Bottom: same defined neurons on both trials; gaps are excluded. No across-trial smoothing.',ha='center',fontsize=11)
    fig.savefig(output/'population_state_fractions_and_changes.png',dpi=180,facecolor='white')
    plt.close(fig)


def plot_association(output,associations,color_by="cluster"):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(13,6),sharex=True,sharey=True)
    palettes={
        'cluster': {0:'#bdbdbd',1:'#1f77b4',2:'#ff7f0e',3:'#2ca02c'},
        'ccf_acronym': {'CP':'#c99419','ACB':'#334b62'},
        'label': {'Unlabeled':'#bdbdbd','D1':'#7b3294','D2':'#008837'},
    }
    colors=palettes[color_by]
    if associations[color_by].isna().any() or not associations[color_by].isin(colors).all():
        raise ValueError(f'Missing or unexpected values in {color_by}.')
    finite=associations[['raw_r','condition_adjusted_r']].to_numpy()
    limit=max(.3,float(np.nanmax(np.abs(finite)))+.035)
    for ax,event in zip(axes,['onset','offset']):
        sub=associations[associations.event.eq(event)]
        ax.plot([-limit,limit],[-limit,limit],color='#999',ls='--',lw=1)
        ax.axhline(0,color='#ddd',lw=.7);ax.axvline(0,color='#ddd',lw=.7)
        for group in colors:
            current=sub[sub[color_by].eq(group)].dropna(subset=['raw_r','condition_adjusted_r'])
            label=('Unclustered' if group==0 else f'C{group}') if color_by=='cluster' else group
            ax.scatter(current.raw_r,current.condition_adjusted_r,color=colors[group],s=24,alpha=.7,label=f'{label} (n={len(current)})',edgecolors='none')
        coloring={'cluster':'','ccf_acronym':' · CP / ACB','label':' · D1 / D2'}[color_by]
        ax.set(title=f'Bout {event}{coloring}',xlabel='Raw neuron–population association (r)',xlim=(-limit,limit),ylim=(-limit,limit))
        ax.legend(loc='upper left',frameon=False,fontsize=9)
        ax.spines[['top','right']].set_visible(False)
        med=sub[['raw_r','condition_adjusted_r']].median()
        ax.text(.98,.04,f'Median r: {med.raw_r:.3f} → {med.condition_adjusted_r:.3f}',transform=ax.transAxes,ha='right',fontsize=11)
    axes[0].set_ylabel('Association after choice/outcome adjustment (r)')
    fig.suptitle('Do individual neurons change with the rest of the population?',fontsize=19,y=.98)
    fig.text(.5,.92,'Each point = one neuron · Target neuron excluded from population reference · At least 50 valid consecutive pairs',ha='center',fontsize=11)
    fig.text(.5,.025,'Adjustment removes mean changes for each of 16 current/next choice-outcome pairs. Descriptive associations, not causal or significance tests.',ha='center',fontsize=10)
    fig.subplots_adjust(left=.085,right=.98,bottom=.16,top=.84,wspace=.13)
    suffix={'cluster':'','ccf_acronym':'_by_region','label':'_by_cell_type'}[color_by]
    fig.savefig(output/f'individual_population_transition_associations{suffix}.png',dpi=180,facecolor='white')
    plt.close(fig)


def plot_similarities(output,trials,units,neuron_similarity,trial_similarity):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig,axes=plt.subplots(2,2,figsize=(15,14))
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#eeeeee')
    ids=trials.trial_index.to_numpy();start,stop=ids.min(),ids.max()
    columns=ids-start
    groups=units.cluster.to_numpy()
    bounds=np.r_[0,np.flatnonzero(np.diff(groups))+1,len(groups)]
    condition=np.full((1,stop-start+1),np.nan)
    condition[0,columns]=[CONDITIONS.index(c) for c in trials.condition]
    task_cmap=ListedColormap(CONDITION_COLORS);task_cmap.set_bad('white')
    for e,event in enumerate(['onset','offset']):
        ax=axes[e,0]
        im=ax.imshow(neuron_similarity[e],cmap=cmap,vmin=-.5,vmax=.5,interpolation='nearest')
        for b in bounds[1:-1]:
            ax.axvline(b-.5,color='black',lw=.6);ax.axhline(b-.5,color='black',lw=.6)
        centers=[(a+b-1)/2 for a,b in zip(bounds[:-1],bounds[1:])]
        labels=[f'C{groups[a]}\n(n={b-a})' for a,b in zip(bounds[:-1],bounds[1:])]
        ax.set(xticks=centers,xticklabels=labels,yticks=centers,yticklabels=labels,
               title=f'Bout {event} · Neuron transition similarity',xlabel='Neuron · existing cluster order',ylabel='Neuron · existing cluster order')
        ax=axes[e,1]
        matrix=np.full((stop-start+1,stop-start+1),np.nan)
        matrix[np.ix_(columns,columns)]=trial_similarity[e]
        ax.imshow(matrix,cmap=cmap,vmin=-.5,vmax=.5,interpolation='nearest',extent=[start-.5,stop+.5,stop+.5,start-.5])
        ax.set(title=f'Bout {event} · Population state similarity',xlabel='Original trial index',ylabel='Original trial index')
        strip=ax.inset_axes([0,1.015,1,.025])
        strip.imshow(condition,cmap=task_cmap,vmin=-.5,vmax=3.5,aspect='auto',interpolation='nearest')
        strip.set_axis_off()
        ax.title.set_y(1.045)
    fig.suptitle('December 10 · Similarity across neurons and across trials',fontsize=22,y=.985)
    fig.text(.5,.951,'Chance-corrected agreement: positive = more matching than expected from category frequencies; zero = chance agreement',ha='center',fontsize=11)
    fig.subplots_adjust(left=.075,right=.89,bottom=.15,top=.90,hspace=.30,wspace=.26)
    color_ax=fig.add_axes([.925,.26,.019,.48])
    fig.colorbar(im,cax=color_ax,extend='both',label='Chance-corrected agreement (κ)')
    fig.legend(handles=[Patch(color=c,label=s.replace('_',' · ').title()) for c,s in zip(CONDITION_COLORS,CONDITIONS)],
               loc='lower center',bbox_to_anchor=(.5,.055),ncol=4,frameon=False)
    fig.text(.5,.035,'Left: directed transitions on the same consecutive pairs (145 neurons). Right: same-neuron timing states at two trials (all 318 available).',ha='center',fontsize=10)
    fig.text(.5,.018,'Gray: undefined comparison or diagonal. Trial gaps are masked. Color saturates beyond ±0.5; full values are saved in CSV.',ha='center',fontsize=10)
    fig.savefig(output/'neuron_and_trial_similarity_matrices.png',dpi=180,facecolor='white')
    plt.close(fig)
