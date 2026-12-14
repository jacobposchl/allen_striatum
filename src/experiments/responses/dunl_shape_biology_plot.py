"""Biological summaries with cell-type colors and readable within-neuron effects."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CELL_COLORS = {'D1': '#d17b31', 'D2': '#347eb8', 'Unlabeled': '#888888'}
OUTCOME_COLORS = {'Reward': '#368c72', 'Omission': '#885fa5'}


def summary_bars(ax, summary, field, groups, variable, colors, ylabel):
    rows = summary[(summary.grouping == field) & (summary.variable == variable)].set_index('group').loc[groups]
    means = 100*rows['mean'].to_numpy()
    errors = np.maximum(np.vstack((means-100*rows.ci_low, 100*rows.ci_high-means)), 0)
    ax.bar(np.arange(len(groups)), means, color=colors, alpha=.8, width=.65)
    ax.errorbar(np.arange(len(groups)), means, yerr=errors, fmt='none', color='.2', capsize=3, lw=1)
    ax.set(xticks=np.arange(len(groups)), xticklabels=[g.replace('Unlabeled','Untagged') for g in groups], ylabel=ylabel)
    ax.axhline(0, lw=.6, color='.5')
    ax.grid(axis='y', alpha=.15)


def draw(cfg, data, table, summary, cache_path, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    summary_bars(axes[0,0], summary, 'label', ['D1','D2','Unlabeled'], 'balanced_rise_fraction',
                 list(CELL_COLORS.values()), 'Trials with early-rise shape (%)')
    axes[0,0].set_title('Cell type')
    summary_bars(axes[0,1], summary, 'ccf_acronym', ['CP','ACB'], 'balanced_rise_fraction',
                 ['#547e96','#ae8d55'], 'Trials with early-rise shape (%)')
    axes[0,1].set_title('Brain region')
    for ax, field in [(axes[0,0], 'label'), (axes[0,1], 'ccf_acronym')]:
        groups = ['D1','D2','Unlabeled'] if field == 'label' else ['CP','ACB']
        for x, group in enumerate(groups):
            animal = table[table[field] == group].groupby(['animal','recording_file']).balanced_rise_fraction.mean().groupby('animal').mean()
            ax.scatter(x+np.linspace(-.12,.12,len(animal)), 100*animal, color='.2', s=14, zorder=4)
        ax.set_ylim(0,100)
    all_rows = summary[(summary.grouping == 'all')].set_index('variable')
    means, lows, highs = [], [], []
    for name in ['reward_rise_fraction','omission_rise_fraction']:
        row = all_rows.loc[name]
        means.append(row['mean']*100); lows.append(row.ci_low*100); highs.append(row.ci_high*100)
    axes[0,2].bar([0,1],means,color=list(OUTCOME_COLORS.values()),width=.65,alpha=.85)
    axes[0,2].errorbar([0,1],means,yerr=[np.array(means)-lows,np.array(highs)-means],fmt='none',color='.2',capsize=3,lw=1)
    animal = table.groupby(['animal','recording_file'])[['reward_rise_fraction','omission_rise_fraction']].mean().groupby('animal').mean()
    for _, row in animal.iterrows():
        axes[0,2].plot([0,1],row.to_numpy()*100,'o-',color='.3',lw=.7,ms=3,alpha=.7)
    axes[0,2].set(title='Reward vs omission: same neurons', xticks=[0,1],xticklabels=['Reward','Omission'],
                   ylabel='Trials with early-rise shape (%)',ylim=(0,100))
    axes[0,2].grid(axis='y',alpha=.15)
    summary_bars(axes[1,0],summary,'label',['D1','D2','Unlabeled'],'controlled_reward_effect',
                 list(CELL_COLORS.values()), 'Reward − omission (percentage points)')
    axes[1,0].set_title('Matched reward effect by cell type')
    summary_bars(axes[1,1],summary,'ccf_acronym',['CP','ACB'],'controlled_reward_effect',
                 ['#547e96','#ae8d55'],'Reward − omission (percentage points)')
    axes[1,1].set_title('Matched reward effect by region')
    for label in ['Unlabeled','D1','D2']:
        group = table[table.label == label]
        axes[1,2].scatter(group.omission_rise_fraction*100,group.reward_rise_fraction*100,s=12,
                         color=CELL_COLORS[label],alpha=.5,linewidths=0,label=label.replace('Unlabeled','Untagged'))
    axes[1,2].plot([0,100],[0,100],ls='--',color='.4',lw=1)
    axes[1,2].set(title='Individual neurons',xlabel='Omission: early-rise trials (%)',
                   ylabel='Reward: early-rise trials (%)',xlim=(0,100),ylim=(0,100))
    axes[1,2].legend(frameon=False,fontsize=8,loc='lower right')
    axes[1,2].grid(alpha=.15)
    fig.savefig(output/'family_preferences.png',dpi=180)
    plt.close(fig)

    cached = np.load(cache_path)
    times = cached['times']
    rates = cached['rates']
    selected = data[data.unit_index.isin(table.unit_index) & data.condition.isin(['Reward','Omission']) & (data['shape'] > 0)]
    raw = rates[selected.cache_row.to_numpy()]
    centered = raw-raw.mean(axis=1,keepdims=True)
    normalized = centered/np.maximum(np.sqrt((centered**2).mean(axis=1,keepdims=True)),1e-12)
    unit_curves = {}
    for (index,condition), rows in selected.reset_index(drop=True).groupby(['unit_index','condition']).indices.items():
        unit_curves[index,condition] = normalized[rows].mean(axis=0)
    fig, axes = plt.subplots(2,3,figsize=(11,5.8),sharex=True,sharey=True,layout='constrained')
    records = []
    for row, region in enumerate(['CP','ACB']):
        for col, label in enumerate(['D1','D2','Unlabeled']):
            ax = axes[row,col]
            group = table[(table.ccf_acronym == region)&(table.label == label)]
            for condition in ['Reward','Omission']:
                animal_curves = []
                for _, animal in group.groupby('animal'):
                    recording_curves = []
                    for _, recording in animal.groupby('recording_file'):
                        recording_curves.append(np.mean([unit_curves[i,condition] for i in recording.unit_index],axis=0))
                    animal_curves.append(np.mean(recording_curves,axis=0))
                curve = np.mean(animal_curves,axis=0)
                ax.plot(times,curve,color=OUTCOME_COLORS[condition],label=condition,lw=1.5)
                records.extend(dict(region=region,label=label,condition=condition,time_s=t,normalized_response=v)
                               for t,v in zip(times,curve))
            ax.axvline(0,color='.5',ls=':',lw=.7)
            ax.axhline(0,color='.6',lw=.6)
            ax.set_title(f'{region} · {label.replace("Unlabeled","Untagged")} · n={len(group)}',color=CELL_COLORS[label])
            ax.grid(alpha=.15)
            if row == 1:
                ax.set_xlabel('Time from go cue (s)')
            if col == 0:
                ax.set_ylabel('Normalized response')
    axes[0,-1].legend(frameon=False,fontsize=9)
    fig.savefig(output/'reward_omission_shapes.png',dpi=180)
    plt.close(fig)

    # Put interpretable outcome examples beside the anatomical/type comparisons.
    fig, axes = plt.subplots(2,3,figsize=(12,6.8),layout='constrained')
    summary_bars(axes[0,0],summary,'label',['D1','D2','Unlabeled'],'balanced_rise_fraction',
                 list(CELL_COLORS.values()),'Trials with early-rise shape (%)')
    axes[0,0].set(title='Cell type',ylim=(0,100))
    summary_bars(axes[0,1],summary,'ccf_acronym',['CP','ACB'],'balanced_rise_fraction',
                 ['#547e96','#ae8d55'],'Trials with early-rise shape (%)')
    axes[0,1].set(title='Brain region',ylim=(0,100))
    tested = table[table.shape_outcome_q.notna()]
    examples = []
    for x,label in enumerate(['D1','D2','Unlabeled']):
        group = tested[tested.label == label]
        responsive = int((group.shape_outcome_q < .05).sum())
        percentage = 100*responsive/len(group)
        axes[0,2].bar(x,percentage,color=CELL_COLORS[label],alpha=.8,width=.65)
        axes[0,2].text(x,percentage+1,f'{responsive}/{len(group)}',ha='center',fontsize=9)
        candidates = group[group.shape_outcome_q < .05]
        chosen = candidates.loc[(candidates.outcome_shape_distance-candidates.outcome_shape_distance.median()).abs().idxmin()]
        index = int(chosen.unit_index)
        ax = axes[1,x]
        for condition in ['Reward','Omission']:
            ax.plot(times,unit_curves[index,condition],color=OUTCOME_COLORS[condition],label=condition,lw=1.7)
        ax.axvline(0,color='.5',ls=':',lw=.7)
        ax.axhline(0,color='.6',lw=.6)
        ax.set(title=f'{label.replace("Unlabeled","Untagged")} · {chosen.ccf_acronym} · neuron {index}',
               xlabel='Time from go cue (s)',ylabel='Normalized response')
        ax.grid(alpha=.15)
        examples.append(dict(unit_index=index,label=label,region=chosen.ccf_acronym,shape_outcome_q=chosen.shape_outcome_q,
                             selection='median full-curve effect magnitude among FDR-significant neurons of this label'))
    axes[0,2].set(title='Reward-related shape changes',xticks=[0,1,2],xticklabels=['D1','D2','Untagged'],
                   ylabel='Neurons passing FDR < 0.05 (%)',ylim=(0,40))
    axes[0,2].grid(axis='y',alpha=.15)
    axes[1,2].legend(frameon=False,fontsize=9)
    fig.savefig(output/'shape_biology.png',dpi=180)
    plt.close(fig)

    import pandas as pd
    pd.DataFrame(examples).to_csv(output/'example_neurons.csv',index=False)
    pd.DataFrame(records).to_csv(output/'condition_response_curves.csv',index=False)
