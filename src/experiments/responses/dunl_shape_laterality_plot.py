"""Compact hemisphere coverage and signed ipsilateral/contralateral shape contrasts."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CELL = {'D1':'#d17b31', 'D2':'#347eb8', 'Unlabeled':'#888888'}
SIDE = {'Left':'#846aa6', 'Right':'#438e88'}


def draw(units, sessions, curves, population, animals, summary, output):
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), layout='constrained')
    animal_ids = sorted(units.animal.unique())
    x = np.arange(len(animal_ids))
    for side, offset in [('Left', -.18), ('Right', .18)]:
        counts = units[units.hemisphere.eq(side)].groupby('animal').size().reindex(animal_ids, fill_value=0)
        bars = axes[0,0].bar(x+offset, counts, .34, color=SIDE[side], label=side)
        axes[0,0].bar_label(bars, fontsize=8, padding=2)
    axes[0,0].set(xticks=x, xticklabels=[str(a) for a in animal_ids], ylabel='Number of neurons', title='Hemisphere coverage', ylim=(0,240))
    axes[0,0].legend(frameon=False, fontsize=9)
    for ax, metric, label, title in [
        (axes[0,1], 'mean_excess_variability', 'Shape variability above noise', 'Variability by recording'),
        (axes[0,2], 'mean_rise_preference', 'Early-rise family preference (%)', 'Shape preference by recording')]:
        multiplier = 100 if metric=='mean_rise_preference' else 1
        for i, animal in enumerate(animal_ids):
            group = sessions[sessions.animal.eq(animal)]
            means = group.groupby('hemisphere')[metric].mean()
            if len(means)==2:
                ax.plot([i-.18,i+.18], multiplier*means.reindex(['Left','Right']), color='.65', lw=1)
            for side, offset in [('Left',-.18),('Right',.18)]:
                sub = group[group.hemisphere.eq(side)]
                if sub.empty:
                    continue
                offsets = np.linspace(-.045,.045,len(sub)) if len(sub)>1 else np.array([0.])
                ax.scatter(i+offset+offsets, multiplier*sub[metric], color=SIDE[side], s=22+sub.units*.25, alpha=.8)
        ax.set(xticks=x, xticklabels=[str(a) for a in animal_ids], ylabel=label, title=title)
        ax.grid(axis='y',alpha=.15)
    names = ['All','Left','Right','D1','D2','Unlabeled','CP','ACB']
    for i, name in enumerate(names):
        mask = np.ones(len(units),dtype=bool) if name=='All' else units[['hemisphere','label','ccf_acronym']].eq(name).any(axis=1)
        sub = units[mask & units.laterality_q.notna()]
        n, k = len(sub), sub.laterality_q.lt(.05).sum()
        color = CELL.get(name,SIDE.get(name,'#566d7e'))
        axes[1,0].bar(i,100*k/n,color=color,width=.7)
        axes[1,0].text(i,100*k/n+1,f'{k}/{n}',ha='center',fontsize=8)
    axes[1,0].set(xticks=np.arange(len(names)),xticklabels=[n.replace('Unlabeled','Untagged') for n in names],
        ylabel='Neurons with shape difference (%)',title='Ipsi / contra sensitivity · FDR < 0.05',ylim=(0,43))
    axes[1,0].tick_params(axis='x',labelrotation=40)
    names = ['All','D1','D2','Unlabeled','CP','ACB']
    family = summary[summary.test.eq('early_rise_preference')].set_index('group')
    for i,name in enumerate(names):
        a = animals[animals.group.eq(name)]
        axes[1,1].scatter(np.full(len(a),i),100*a.contra_minus_ipsi_rise,s=20,color='.65',zorder=2)
        axes[1,1].scatter(i,100*family.loc[name,'effect'],s=65,marker='_',linewidth=3,color=CELL.get(name,'#334c5d'),zorder=3)
    axes[1,1].axhline(0,color='.4',lw=.8)
    axes[1,1].set(xticks=np.arange(len(names)),xticklabels=[n.replace('Unlabeled','Untagged') for n in names],
        ylabel='Contra − ipsi early-rise preference (pp)',title='Family preference · dots = animals')
    axes[1,1].tick_params(axis='x',labelrotation=40)
    for name,color in [('All','#344b59'),('D1',CELL['D1']),('D2',CELL['D2'])]:
        sub=population[population.group.eq(name)]
        axes[1,2].plot(sub.time_s,sub.contra_minus_ipsi,color=color,label=name,lw=1.8)
    axes[1,2].axhline(0,color='.5',lw=.7);axes[1,2].axvline(0,color='.7',lw=.7,ls=':')
    axes[1,2].set(xlabel='Time from go cue (s)',ylabel='Contra − ipsi normalized shape',title='Mean direction of curve change')
    axes[1,2].legend(frameon=False,fontsize=9)
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.12)
    fig.savefig(output/'laterality_overview.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,layout='constrained')
    for ax,name in zip(axes.flat,['Left','Right','D1','D2','CP','ACB']):
        mask=units[['hemisphere','label','ccf_acronym']].eq(name).any(axis=1)
        selected=units[mask & units.laterality_q.notna()].set_index('unit_index')
        matrix=curves[curves.unit_index.isin(selected.index)].pivot(index='unit_index',columns='time_s',values='contra_minus_ipsi')
        for index,row in matrix.iterrows():
            ax.plot(matrix.columns,row,color=CELL.get(name,SIDE.get(name,'#657a87')),alpha=.06,lw=.6)
        sub=population[population.group.eq(name)]
        ax.plot(sub.time_s,sub.contra_minus_ipsi,color='black',lw=2)
        ax.axhline(0,color='.5',lw=.7);ax.axvline(0,color='.7',lw=.7,ls=':')
        q=summary.loc[summary.group.eq(name)&summary.test.eq('common_direction_curve'),'q'].iloc[0]
        ax.set(title=f'{name} · {len(selected)} neurons · mean-curve q={q:.3f}',ylim=(-1.6,1.6))
    for ax in axes[1]:
        ax.set_xlabel('Time from go cue (s)')
    for ax in axes[:,0]:
        ax.set_ylabel('Contra − ipsi normalized shape')
    fig.savefig(output/'laterality_curve_diversity.png',dpi=180);plt.close(fig)


def draw_examples(meta, shapes, times, units, cfg, output):
    candidates = units[units.laterality_q.lt(.05)].sort_values('laterality_shape_distance', ascending=False)
    selections = [candidates[candidates.label.eq('D1')].iloc[0],
                  candidates[candidates.label.eq('D2')].iloc[0],
                  candidates[candidates.label.eq('Unlabeled') & candidates.hemisphere.eq('Left')].iloc[0],
                  candidates[candidates.hemisphere.eq('Right')].iloc[0]]
    fig, axes = plt.subplots(2,2,figsize=(10,6),sharex=True,layout='constrained')
    records = []
    for ax,unit in zip(axes.flat,selections):
        data = meta[meta.unit_index.eq(unit.unit_index) & meta.condition.isin(['Reward','Omission']) & meta['shape'].gt(0)].copy()
        data['contra'] = data.choice.ne(unit.hemisphere)
        data['block'] = data.source_trial_row // cfg.trial_block_size
        pairs, weights = [], []
        for _,group in data.groupby(['condition','block']):
            n_contra = group.contra.sum()
            n_ipsi = len(group)-n_contra
            if not n_contra or not n_ipsi:
                continue
            pairs.append(np.stack([shapes[group.loc[group.contra.eq(side),'test_row']].mean(axis=0) for side in [False,True]]))
            weights.append(n_contra*n_ipsi/len(group))
        means = np.average(pairs,axis=0,weights=weights)*np.sqrt(shapes.shape[1])
        for curve,name,color in zip(means,['Ipsi','Contra'],['#977443','#397ca2']):
            n = int(unit.ipsi_trials if name=='Ipsi' else unit.contra_trials)
            ax.plot(times,curve,color=color,lw=2,label=f'{name} · {n} trials')
            records.extend(dict(unit_index=unit.unit_index,side=name,time_s=t,normalized_shape=y) for t,y in zip(times,curve))
        ax.axhline(0,color='.7',lw=.7);ax.axvline(0,color='.7',lw=.7,ls=':')
        ax.set(title=f'#{int(unit.unit_index)} · {unit.label.replace("Unlabeled","Untagged")} · {unit.ccf_acronym} · {unit.hemisphere}\nq = {unit.laterality_q:.3f}',ylabel='Normalized response shape')
        ax.legend(frameon=False,fontsize=9);ax.grid(axis='y',alpha=.12)
    for ax in axes[1]:
        ax.set_xlabel('Time from go cue (s)')
    fig.savefig(output/'laterality_neuron_examples.png',dpi=180);plt.close(fig)
    pd.DataFrame(records).to_csv(output/'laterality_example_curves.csv',index=False)
