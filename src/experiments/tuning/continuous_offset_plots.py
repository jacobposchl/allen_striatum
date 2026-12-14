"""Rolling first-bout response trajectories and exploratory neuron screening."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_screen(candidates,metrics,output,width):
    fig,axes=plt.subplots(1,2,figsize=(12,6),sharex=True,sharey=True)
    for ax,side in zip(axes,['Left','Right']):
        part=candidates.loc[candidates.choice.eq(side)].dropna(subset=['discovery_r','validation_r'])
        for take,color,label in [(~part.replicated,'#aaaaaa','Other screened neurons'),
                                 (part.replicated&~part.stable_all_four,'#3d83b4','Pass two-set screen'),
                                 (part.stable_all_four,'#b64f83','Pass all four splits')]:
            ax.scatter(part.loc[take,'discovery_r'],part.loc[take,'validation_r'],s=22,color=color,alpha=.7,label=label)
        for row in part.loc[part.stable_all_four].head(3).itertuples():ax.annotate(str(row.unit_id),(row.discovery_r,row.validation_r),fontsize=9,xytext=(4,4),textcoords='offset points')
        for v in [-.5,0,.5]:
            ax.axhline(v,color='#999999',ls='--' if v else '-',lw=.7)
            ax.axvline(v,color='#999999',ls='--' if v else '-',lw=.7)
        ax.set(title=f'{side} choice · {len(part)} neurons',xlim=(-1.03,1.03),ylim=(-1.03,1.03),
               xlabel='Discovery-set correlation with decoding AUC',ylabel='Disjoint-test-set correlation')
        ax.spines[['top','right']].set_visible(False)
    axes[1].legend(frameon=False,fontsize=9,loc='upper left')
    fig.suptitle('December 10 · Neuron-specific offset-tuning / decoding candidates',fontsize=17)
    fig.tight_layout(rect=(0,.17,1,.93))
    fig.text(.03,.025,'Select each neuron’s strongest signed feature in discovery trials; evaluate that same feature in complementary held-out trials.\n'
             'Screen: same sign and |r| ≥ 0.5. Four-split sensitivity changes the interleaved chunk phase.\n'
             f'Each split uses a fixed decoder across time and rolling {width}-test-trial windows. Overlapping windows are dependent.\n'
             'These are exploratory candidates, not statistically significant subsets; no multiple-testing-adjusted inference is claimed.',fontsize=10)
    fig.savefig(output/'candidate_replication.png',dpi=180);plt.close(fig)


def edges_from_centers(values):
    if len(values)==1:return np.array([values[0]-.5,values[0]+.5])
    mid=(values[:-1]+values[1:])/2
    return np.r_[values[0]-(mid[0]-values[0]),mid,values[-1]+(values[-1]-mid[-1])]


def plot_example(unit,side,metrics,profiles,units,times,candidates,output,width):
    j=int(np.flatnonzero(units.id.to_numpy()==unit)[0])
    info=units.iloc[j]
    part=metrics.loc[metrics.unit_id.eq(unit)&metrics.choice.eq(side)&metrics.split.eq(0)].sort_values('center_minute')
    if len(part)<2:return
    fig=plt.figure(figsize=(13,12))
    grid=fig.add_gridspec(3,2,height_ratios=[2.4,1,1],hspace=.45,wspace=.25)
    centers=part.center_minute.to_numpy();yedges=edges_from_centers(centers)
    xedges=edges_from_centers(times)
    for col,(outcome,label) in enumerate([(1,'Reward'),(0,'Omission')]):
        ax=fig.add_subplot(grid[0,col])
        curves=np.array([profiles[(0,side,int(w))][1][outcome,j] for w in part.window])
        mean=curves.mean(1,keepdims=True);std=curves.std(1,keepdims=True)
        standardized=np.divide(curves-mean,std,out=np.zeros_like(curves),where=std>1e-10)
        im=ax.pcolormesh(xedges,yedges,standardized,cmap='RdBu_r',vmin=-2.5,vmax=2.5,shading='flat',rasterized=True)
        ax.axvline(0,color='#6c2da8',lw=1.5,label='Bout offset')
        duration=part.reward_duration_s if outcome else part.omission_duration_s
        ax.plot(-duration,centers,'--',color='#13852c',lw=1.5,label='Mean bout onset')
        ax.set(title=f'{label} · response shape',xlabel='Time from first-bout offset (s)',ylabel='Recording time (min)',xlim=(-1,1),ylim=(yedges[-1],yedges[0]))
        if col==0:ax.legend(frameon=False,fontsize=9,loc='lower left')
    cax=fig.add_axes([.925,.52,.012,.35]);fig.colorbar(im,cax=cax,label='Within-window firing-rate z-score')
    candidate=candidates.loc[candidates.unit_id.eq(unit)&candidates.choice.eq(side)]
    selected_feature=candidate.iloc[0].feature if len(candidate) else ''
    second_fields=['reward_balance','omission_balance'];second_label='(Post − pre) / (post + pre) firing'
    if selected_feature in ['rate_separation','shape_separation']:
        second_fields=[selected_feature]
        second_label='Reward − omission mean firing (Hz)' if selected_feature=='rate_separation' else 'Reward–omission shape difference (1 − r)'
    for col,(fields,ylabel) in enumerate([(['reward_peak_s','omission_peak_s'],'Peak time relative to offset (s)'),(second_fields,second_label)]):
        ax=fig.add_subplot(grid[1,col])
        for field,color,label in zip(fields,['#009e73','#e69f00'],['Reward','Omission']):
            ax.plot(centers,part[field],'o-',ms=3,color=color,label=label if len(fields)>1 else 'Selected feature')
        ax.axhline(0,color='gray',lw=.7);ax.set(xlabel='Recording time (min)',ylabel=ylabel)
        if len(fields)>1:ax.set_ylim(-1.05,1.05)
        ax.legend(frameon=False,fontsize=9);ax.spines[['top','right']].set_visible(False)
    ax=fig.add_subplot(grid[2,:])
    for split,color,label in [(0,'#2868a2','Discovery held-out set'),(1,'#b64f83','Complementary held-out set')]:
        g=metrics.loc[metrics.unit_id.eq(unit)&metrics.choice.eq(side)&metrics.split.eq(split)].sort_values('center_minute')
        ax.plot(g.center_minute,g.individual_auc,'o-',ms=3,color=color,label=label)
    ax.plot(centers,part.population_auc,'--',color='#777777',label='Population · discovery trials')
    ax.axhline(.5,color='gray',lw=.7);ax.set(xlabel='Recording time (min)',ylabel='Local held-out outcome AUC',ylim=(0,1.03))
    ax.legend(frameon=False,fontsize=9,ncol=3,loc='lower left');ax.spines[['top','right']].set_visible(False)
    description=''
    if len(candidate):
        row=candidate.iloc[0]
        description=f'\nScreened feature: {row.feature} · discovery r={row.discovery_r:.2f}; validation r={row.validation_r:.2f}; relative validation r={row.validation_relative_r:.2f}'
    fig.suptitle(f'December 10 · Unit {unit} · {info.brain_region} · {info.label} · {side} choice'+description,fontsize=14,y=.98)
    fig.subplots_adjust(left=.09,right=.89,top=.9,bottom=.13)
    fig.text(.03,.025,'First post-cue bout only. 50-ms bins and Gaussian σ=50 ms; response heatmaps use discovery-set trials.\n'
             f'Each row averages a rolling window of {width} held-out same-choice trials; widths in minutes vary. Signed peak excludes boundary maxima.\n'
             'Offset-aligned activity can include bout-onset responses (green). Curves use a fixed decoder within each test set.\n'
             'Screening correlations are descriptive; overlapping windows, population context, and shared behavior limit interpretation.',fontsize=10)
    fig.savefig(output/f'unit_{unit}_{side.lower()}_continuous.png',dpi=180);plt.close(fig)
