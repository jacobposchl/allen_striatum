"""Individual-neuron rankings and trial-by-trial DUNL response galleries."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

CELL={'D1':'#d17b31','D2':'#347eb8','Unlabeled':'#888888'}
FAMILY={1:'#765a9e',2:'#3b8d80'}
OUTCOME={'Reward':'#368c72','Omission':'#b05d8c','No response':'.25','Excluded':'.9'}
CHOICE={'Left':'#bf953c','Right':'#5278ae','None':'.8'}


def draw(cfg,meta,shapes,times,table,events,output):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    ranked=table[table.variability_rank.notna()]
    top=ranked.head(15)
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained')
    axes[0,0].barh(np.arange(len(top)),top.excess_shape_variability,color=[CELL[x] for x in top.label])
    axes[0,0].set(yticks=np.arange(len(top)),yticklabels=[f'#{r.unit_index} · {r.label.replace("Unlabeled","Untagged")} · {r.ccf_acronym}' for r in top.itertuples()],
                  xlabel='Shape variability above noise control',title='Largest shape changes')
    axes[0,0].invert_yaxis();axes[0,0].grid(axis='x',alpha=.15)
    rng=np.random.default_rng(0)
    for ax,field,names,colors in [(axes[0,1],'label',['D1','D2','Unlabeled'],list(CELL.values())),
                                 (axes[0,2],'ccf_acronym',['CP','ACB'],['#547e96','#ae8d55'])]:
        values=[ranked.loc[ranked[field]==name,'excess_shape_variability'].to_numpy() for name in names]
        ax.boxplot(values,positions=np.arange(len(names)),widths=.45,showfliers=False,medianprops={'color':'black'})
        for x,(v,color) in enumerate(zip(values,colors)):
            ax.scatter(x+rng.uniform(-.18,.18,len(v)),v,s=6,color=color,alpha=.25,linewidths=0)
        ax.set(xticks=np.arange(len(names)),xticklabels=[x.replace('Unlabeled','Untagged') for x in names],
               ylabel='Shape variability above noise control',title='Cell type' if field=='label' else 'Region')
        ax.axhline(0,color='.5',lw=.7);ax.grid(axis='y',alpha=.15)
    for name,color in CELL.items():
        sub=ranked[ranked.label==name]
        axes[1,0].scatter(sub.mean_rate_hz,sub.excess_shape_variability,s=9,color=color,alpha=.45,linewidths=0,label=name.replace('Unlabeled','Untagged'))
    axes[1,0].set(xscale='log',xlabel='Mean test firing rate (Hz)',ylabel='Shape variability above noise control',title='Rate dependence')
    axes[1,0].legend(frameon=False,fontsize=8);axes[1,0].grid(alpha=.15)
    cut=len(ranked)//4
    subsets=[ranked.head(cut),ranked.iloc[cut:]]
    for j,(field,label,color) in enumerate([('shape_outcome_q','Reward / omission','#368c72'),('choice_q','Left / right','#5278ae'),('response_q','Response / no response','.35')]):
        values=[]
        for sub in subsets:
            valid=sub[field].notna()
            values.append(100*(sub.loc[valid,field]<.05).mean())
        positions=np.arange(2)+(j-1)*.25
        bars=axes[1,1].bar(positions,values,width=.23,color=color,label=label)
        axes[1,1].bar_label(bars,fmt='%.0f%%',padding=3,fontsize=9)
    axes[1,1].set(xticks=[0,1],xticklabels=['Most variable 25%','Remaining 75%'],ylabel='Neurons with association, FDR < 0.05 (%)',title='Relation to trial type',ylim=(0,100))
    axes[1,1].legend(frameon=False,fontsize=8);axes[1,1].grid(axis='y',alpha=.15)
    axes[1,2].scatter(ranked.family_switch_fraction*100,ranked.excess_shape_variability,s=10,color='#507e76',alpha=.4,linewidths=0)
    axes[1,2].set(xlabel='Adjacent trials changing broad family (%)',ylabel='Shape variability above noise control',title='Broad-family switching')
    axes[1,2].grid(alpha=.15)
    fig.savefig(output/'flexibility_overview.png',dpi=180);plt.close(fig)

    neuron_gallery(meta,shapes,times,ranked.head(cfg.example_neurons),output,'most_variable_neurons')
    neuron_gallery(meta,shapes,times,ranked.groupby('label',sort=False).head(1),output,'cell_type_examples')

    # Directional changes conditioned on the preceding family, in the most-variable quartile.
    top_ids=set(ranked.head(cut).unit_index)
    e=events[events.unit_index.isin(top_ids)&events.from_outcome.isin(['Reward','Omission'])&events.to_outcome.isin(['Reward','Omission'])].copy()
    names=[('Omission','Omission'),('Omission','Reward'),('Reward','Omission'),('Reward','Reward')]
    fig,axes=plt.subplots(1,2,figsize=(9,3.3),sharey=True,layout='constrained')
    summaries=[]
    for ax,state in zip(axes,[1,2]):
        values=[]
        for a,b in names:
            selected=e[(e.from_outcome==a)&(e.to_outcome==b)&(e.from_shape==state)]
            neuron=selected.groupby('unit_index').agg(n=('switched_family','size'),fraction=('switched_family','mean'))
            neuron=neuron[neuron.n>=cfg.minimum_trials_per_condition]
            values.append(100*neuron.fraction.mean())
            summaries.append(dict(from_shape=state,to_shape=3-state,from_outcome=a,to_outcome=b,units=len(neuron),switch_fraction=neuron.fraction.mean()))
        bars=ax.bar(np.arange(4),values,color=FAMILY[3-state],alpha=.85)
        ax.bar_label(bars,fmt='%.0f%%',padding=3,fontsize=9)
        ax.set(title='Dip → rise' if state==1 else 'Rise → dip',xticks=np.arange(4),
               xticklabels=['O → O','O → R','R → O','R → R'],xlabel='Previous → current outcome (R reward, O omission)',ylim=(0,100))
        ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Transitions changing family (%)')
    fig.savefig(output/'switches_by_trial_outcome.png',dpi=180);plt.close(fig)
    pd.DataFrame(summaries).to_csv(output/'outcome_transition_summary.csv',index=False)

    e=events[events.unit_index.isin(top_ids)&events.from_outcome.ne('Excluded')&events.to_outcome.ne('Excluded')].copy()
    e['from_response']=e.from_outcome.ne('No response')
    e['to_response']=e.to_outcome.ne('No response')
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),sharey=True,layout='constrained')
    records=[]
    for ax,state in zip(axes,[1,2]):
        values=[]
        for previous,current in [(True,True),(True,False),(False,True),(False,False)]:
            selected=e[(e.from_response==previous)&(e.to_response==current)&(e.from_shape==state)]
            neuron=selected.groupby('unit_index').agg(n=('switched_family','size'),fraction=('switched_family','mean'))
            neuron=neuron[neuron.n>=cfg.minimum_trials_per_condition]
            values.append(100*neuron.fraction.mean())
            records.append(dict(from_shape=state,to_shape=3-state,from_response=previous,to_response=current,
                                units=len(neuron),pairs=neuron.n.sum(),switch_fraction=neuron.fraction.mean()))
        bars=ax.bar(np.arange(4),values,color=FAMILY[3-state],alpha=.85)
        ax.bar_label(bars,fmt='%.0f%%',padding=3,fontsize=9)
        ax.set(title='Dip → rise' if state==1 else 'Rise → dip',xticks=np.arange(4),
               xticklabels=['Response\n→ response','Response\n→ none','None\n→ response','None\n→ none'],ylim=(0,100))
        ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Transitions changing family (%)')
    fig.savefig(output/'switches_by_response.png',dpi=180);plt.close(fig)
    pd.DataFrame(records).to_csv(output/'response_transition_summary.csv',index=False)


def neuron_gallery(meta,shapes,times,examples,output,name):
    examples.to_csv(output/f'{name}_units.csv',index=False)
    fig=plt.figure(figsize=(14,2.25*len(examples)+.6),layout='constrained')
    grid=fig.add_gridspec(len(examples),4,width_ratios=[1.35,1,1,1])
    curve_rows=[]
    for row,neuron in enumerate(examples.itertuples()):
        index=int(neuron.unit_index)
        local=meta[meta.unit_index==index]
        r=local.test_row.to_numpy()
        shown=shapes[r]*np.sqrt(len(times))
        shown=shown.copy();shown[local['shape'].to_numpy()==0]=np.nan
        subgrid=grid[row,0].subgridspec(1,4,width_ratios=[16,1,1,1],wspace=.06)
        ax=fig.add_subplot(subgrid[0,0])
        cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('.8')
        im=ax.imshow(shown,aspect='auto',interpolation='nearest',cmap=cmap,vmin=-2.5,vmax=2.5,
                     extent=[times[0],times[-1],len(r)+.5,.5])
        ax.set(title=f'#{index} · {neuron.label.replace("Unlabeled","Untagged")} · {neuron.ccf_acronym}',ylabel='Test trials in order')
        ax.axvline(0,color='.3',ls=':',lw=.6)
        stripes=[(local['shape'].to_numpy(),ListedColormap(['.8',FAMILY[1],FAMILY[2]]),'Shape',2),
                 (local.condition.map({'Reward':0,'Omission':1,'No response':2,'Excluded':3}).to_numpy(),ListedColormap(list(OUTCOME.values())),'Outcome',3),
                 (local.choice.map({'Left':0,'Right':1,'None':2}).fillna(2).to_numpy(),ListedColormap(list(CHOICE.values())),'Choice',2)]
        for col,(value,cmap,stripe_name,maximum) in enumerate(stripes,1):
            strip=fig.add_subplot(subgrid[0,col])
            strip.imshow(value[:,None],aspect='auto',cmap=cmap,vmin=0,vmax=maximum,interpolation='nearest')
            strip.set(xticks=[],yticks=[])
            if row==len(examples)-1:
                strip.set_xlabel(stripe_name,rotation=90,fontsize=8)
        for column,field,groups,colors,title in [(1,'shape',[1,2],FAMILY,'Broad response families'),
            (2,'condition',['Reward','Omission','No response'],OUTCOME,'Trial outcome / no response'),
            (3,'choice',['Left','Right'],CHOICE,'Left versus right choice')]:
            panel=fig.add_subplot(grid[row,column])
            for group in groups:
                selected=(local[field].to_numpy()==group)&(local['shape'].to_numpy()>0)
                if not selected.any():
                    continue
                curve=shown[selected].mean(axis=0)
                label=f'Family {group}' if field=='shape' else str(group)
                panel.plot(times,curve,color=colors[group],lw=1.5,label=label)
                curve_rows.extend(dict(unit_index=index,variable=field,condition=group,time_s=t,normalized_response=v,trials=int(selected.sum())) for t,v in zip(times,curve))
            panel.axhline(0,color='.6',lw=.6);panel.axvline(0,color='.4',ls=':',lw=.6)
            panel.grid(alpha=.13)
            if row==0:
                from matplotlib.lines import Line2D
                panel.set_title(title,fontsize=10)
                handles=[Line2D([0],[0],color=colors[g],label=f'Family {g}' if field=='shape' else str(g)) for g in groups]
                panel.legend(handles=handles,frameon=False,fontsize=8,loc='upper right')
            if row==len(examples)-1:
                panel.set_xlabel('Time from go cue (s)')
            panel.set_ylabel('Normalized response',fontsize=8)
        if row==len(examples)-1:
            ax.set_xlabel('Time from go cue (s)')
    fig.savefig(output/f'{name}.png',dpi=180);plt.close(fig)
    pd.DataFrame(curve_rows).to_csv(output/f'{name}_curves.csv',index=False)

