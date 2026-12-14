"""Plots for chronological timing-state sequences and transition groups."""
import numpy as np


def plot_sequences(output, trials, units, states, order, events, tolerance):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, to_rgb
    from matplotlib.patches import Patch

    colors = ['#bdbdbd', '#2874ac', '#36bd27', '#d7524d']
    metadata_colors = {'CP':'#c99419','ACB':'#334b62','D1':'#7b3294','D2':'#008837','Unlabeled':'#bdbdbd'}
    conditions = ['left_reward','right_reward','left_omission','right_omission']
    condition_colors = ['#cc79a7','#7560bc','#e69f00','#24957c']
    source_ids = trials.trial_index.to_numpy()
    first, last = source_ids.min(), source_ids.max()
    trial_columns = source_ids - first
    n_columns = last - first + 1
    selected = units.iloc[order]
    cluster_ids = selected.cluster.to_numpy()
    changes = np.r_[0,np.flatnonzero(np.diff(cluster_ids))+1,len(order)]
    fig = plt.figure(figsize=(20, 13))
    layout = fig.add_gridspec(4, 4, width_ratios=[.008,.008,.014,1],
                             height_ratios=[.055,1,.055,1],left=.095,right=.97,
                             top=.85,bottom=.10,wspace=.009,hspace=.08)
    for e,event in enumerate(events):
        ax = fig.add_subplot(layout[e*2+1,3])
        values = np.full((len(order),n_columns),np.nan)
        values[:,trial_columns] = states[order,:,e] + 1
        cmap = ListedColormap(colors)
        cmap.set_bad('white')
        ax.imshow(values,origin='upper',aspect='auto',interpolation='nearest',cmap=cmap,vmin=-.5,vmax=3.5,
                  extent=[first-.5,last+.5,len(order)+.5,.5])
        ax.set_yticks([])
        ax.set_xticks([0,100,200,300,400,500])
        if e < len(events)-1:
            ax.tick_params(axis='x', labelbottom=False)
        if e==len(events)-1:
            ax.set_xlabel('Original trial index · chronological order',fontsize=13)
        for boundary in changes[1:-1]:
            ax.axhline(boundary+.5,color='black',lw=1.1)
        for column, field in enumerate(['ccf_acronym','label','cluster']):
            strip = fig.add_subplot(layout[e*2+1,column])
            if field == 'cluster':
                rgb = np.array([plt.get_cmap('tab10')((value-1)%10)[:3] for value in cluster_ids])[:,None,:]
            else:
                rgb = np.array([to_rgb(metadata_colors[value]) for value in selected[field]])[:,None,:]
            strip.imshow(rgb,aspect='auto',interpolation='nearest',extent=[0,1,len(order)+.5,.5])
            strip.set_xticks([])
            strip.set_yticks([])
            strip.set_title({'ccf_acronym':'Region','label':'Type','cluster':'Group'}[field],fontsize=8,rotation=90,pad=5)
            for spine in strip.spines.values(): spine.set_visible(False)
            if column==0:
                centers = [(a+b+1)/2 for a,b in zip(changes[:-1],changes[1:])]
                names = [f'C{cluster_ids[a]}\nn={b-a}' for a,b in zip(changes[:-1],changes[1:])]
                strip.set_yticks(centers,names)
                strip.tick_params(axis='y',length=0,pad=8,labelsize=11)
                strip.set_ylabel(f'Bout {event}',labelpad=30,fontsize=16)
        bar = fig.add_subplot(layout[e*2,3])
        condition_image = np.full((1,n_columns),np.nan)
        condition_image[0,trial_columns] = [conditions.index(c) for c in trials.condition]
        condition_cmap = ListedColormap(condition_colors)
        condition_cmap.set_bad('white')
        bar.imshow(condition_image,aspect='auto',interpolation='nearest',cmap=condition_cmap,vmin=-.5,vmax=3.5,
                   extent=[first-.5,last+.5,0,1])
        bar.set_axis_off()
    fig.suptitle('December 10 · Neurons grouped by consecutive-trial timing transitions',fontsize=22,y=.975)
    fig.text(.53,.941,f'{len(order)} supported neurons · Exploratory groups · Individual trials, without across-trial averaging',
             ha='center',fontsize=13)
    state_legend=[Patch(color=color,label=label) for color,label in zip(colors,['Undefined','Before (< −100 ms)','Near (±100 ms)','After (> +100 ms)'])]
    fig.legend(handles=state_legend,loc='upper center',bbox_to_anchor=(.53,.926),ncol=4,frameon=False)
    fig.legend(handles=[Patch(color=color,label=name.replace('_',' · ').title()) for color,name in zip(condition_colors,conditions)],
               loc='upper center',bbox_to_anchor=(.53,.897),ncol=4,frameon=False)
    fig.legend(handles=[Patch(color=color,label=name) for name,color in metadata_colors.items()],
               loc='lower center',bbox_to_anchor=(.53,.029),ncol=5,frameon=False)
    fig.text(.53,.012,'White columns: excluded source trials; transitions do not cross these gaps. Gray: undefined peak, excluded from sequence similarity.',ha='center',fontsize=10)
    fig.savefig(output/'clustered_trial_state_sequences.png',dpi=180,facecolor='white')
    plt.close(fig)


def plot_transition_matrices(output, table, events):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    groups = sorted(table.loc[table.cluster>0,'cluster'].unique())
    fig,axes=plt.subplots(len(groups),len(events),figsize=(10,3.5*len(groups)+1.5),squeeze=False)
    for r,group in enumerate(groups):
        for e,event in enumerate(events):
            sub=table[(table.cluster==group)&(table.event==event)]
            matrix=sub.groupby(['from_state','to_state']).probability.mean().unstack().reindex(index=['Before','Near','After'],columns=['Before','Near','After'])
            counts=sub.groupby('from_state').probability.count().reindex(['Before','Near','After']).to_numpy()//3
            ax=axes[r,e]
            im=ax.imshow(matrix.to_numpy()*100,cmap='Blues',vmin=0,vmax=100)
            for a in range(3):
                for b in range(3):
                    value=matrix.iloc[a,b]*100
                    ax.text(b,a,f'{value:.0f}%' if np.isfinite(value) else '—',ha='center',va='center',color='white' if value>60 else 'black',fontsize=13)
            ax.set_xticks(range(3),['Before','Near','After'])
            ax.set_yticks(range(3),[f'{name}\n(n={count})' for name,count in zip(['Before','Near','After'],counts)])
            ax.set_title(f'C{group} · Bout {event} · {sub.unit_id.nunique()} neurons')
            if r==len(groups)-1: ax.set_xlabel('Next trial state')
            if e==0: ax.set_ylabel('Current trial state')
    fig.suptitle('Timing transitions within each group',fontsize=20,y=.98)
    fig.text(.5,.935,'Equal-neuron mean probabilities · Each row sums to 100% · Defined consecutive pairs only',ha='center',fontsize=11)
    fig.subplots_adjust(left=.12,right=.85,bottom=.10,top=.87,wspace=.45,hspace=.55)
    cax=fig.add_axes([.90,.22,.025,.50])
    fig.colorbar(im,cax=cax,label='Probability (%)')
    fig.savefig(output/'cluster_transition_probabilities.png',dpi=180,facecolor='white')
    plt.close(fig)


def plot_cell_type_composition(source):
    """Show all-unit composition and D1/D2 proportions among labeled members."""
    from pathlib import Path
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    source = Path(source)
    units = pd.read_csv(source / 'neuron_clusters.csv')
    assert units.id.is_unique
    clustered = units.loc[units.cluster > 0]
    counts = pd.crosstab(clustered.cluster, clustered.label).reindex(
        columns=['D1', 'D2', 'Unlabeled'], fill_value=0)
    if counts.to_numpy().sum() != len(clustered):
        raise ValueError('Unexpected cell-type labels in the cluster table.')
    totals = counts.sum(axis=1)
    labeled = counts[['D1', 'D2']].sum(axis=1)
    summary = counts.copy()
    summary['total_neurons'] = totals
    summary['labeled_neurons'] = labeled
    summary['D1_percent_of_labeled'] = 100 * counts.D1 / labeled.replace(0, np.nan)
    summary['D2_percent_of_labeled'] = 100 * counts.D2 / labeled.replace(0, np.nan)
    summary.to_csv(source / 'cluster_cell_type_composition.csv')
    colors = {'D1': '#7b3294', 'D2': '#008837', 'Unlabeled': '#bdbdbd'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    for ax, columns, denominator, title in [
        (axes[0], list(colors), totals, 'All neurons in each cluster'),
        (axes[1], ['D1', 'D2'], labeled, 'D1/D2-labeled neurons only'),
    ]:
        bottom = np.zeros(len(counts))
        for label in columns:
            heights = 100 * counts[label].to_numpy() / denominator.replace(0, np.nan).to_numpy()
            ax.bar(np.arange(len(counts)), heights, bottom=bottom, width=.6, color=colors[label])
            for x, (height, count) in enumerate(zip(heights, counts[label])):
                if np.isfinite(height) and height > 0:
                    ax.text(x, bottom[x] + height / 2, f'{count}\n({height:.1f}%)', ha='center',
                            va='center', fontsize=12, color='black' if label == 'Unlabeled' else 'white')
            bottom += heights
        ax.set(xticks=np.arange(len(counts)),
               xticklabels=[f'C{cluster}\nn = {n}' for cluster, n in zip(counts.index, denominator)],
               ylim=(0, 100), title=title)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Percentage of neurons')
    pooled = 100 * counts.D1.sum() / labeled.sum()
    axes[1].axhline(pooled, color='#333333', ls='--', lw=1.2)
    fig.suptitle('December 10 · Cell types in transition-sequence clusters', fontsize=18, y=.97)
    fig.legend(handles=[Patch(color=color, label=label) for label, color in colors.items()],
               loc='upper center', bbox_to_anchor=(.5, .915), ncol=3, frameon=False)
    fig.text(.5, .04, f'Dashed line: pooled D1 proportion among labeled clustered neurons ({pooled:.1f}%). '
             f'{len(units)-len(clustered)} neurons lacked sufficient transition coverage and were not clustered.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.07, right=.985, top=.79, bottom=.17, wspace=.14)
    path = source / 'cluster_cell_type_composition.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(summary.to_string())
    print(path)


def plot_region_composition(source):
    """Show CP/ACB counts and percentages in the existing transition clusters."""
    from pathlib import Path
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    source = Path(source)
    units = pd.read_csv(source / 'neuron_clusters.csv')
    assert units.id.is_unique
    clustered = units.loc[units.cluster > 0]
    counts = pd.crosstab(clustered.cluster, clustered.ccf_acronym).reindex(
        columns=['CP', 'ACB'], fill_value=0)
    if counts.to_numpy().sum() != len(clustered):
        raise ValueError('Unexpected anatomical regions in the cluster table.')
    totals = counts.sum(axis=1)
    summary = counts.copy()
    summary['total_neurons'] = totals
    for region in ['CP', 'ACB']:
        summary[f'{region}_percent'] = 100 * counts[region] / totals
    summary.to_csv(source / 'cluster_region_composition.csv')
    fig, ax = plt.subplots(figsize=(8, 6))
    bottom = np.zeros(len(counts))
    for region, color in [('CP', '#c99419'), ('ACB', '#334b62')]:
        heights = 100 * counts[region].to_numpy() / totals.to_numpy()
        ax.bar(np.arange(len(counts)), heights, bottom=bottom, width=.6, color=color, label=region)
        for x, (height, count) in enumerate(zip(heights, counts[region])):
            ax.text(x, bottom[x] + height / 2, f'{count}\n({height:.1f}%)', ha='center',
                    va='center', fontsize=14, color='black' if region == 'CP' else 'white')
        bottom += heights
    pooled = 100 * counts.CP.sum() / totals.sum()
    ax.axhline(pooled, color='#333333', ls='--', lw=1.2)
    ax.set(xticks=np.arange(len(counts)),
           xticklabels=[f'C{cluster}\nn = {n}' for cluster, n in zip(counts.index, totals)],
           ylim=(0, 100), ylabel='Percentage of neurons')
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · CP/ACB in transition-sequence clusters', fontsize=16, y=.97)
    fig.legend(loc='upper center', bbox_to_anchor=(.5, .91), ncol=2, frameon=False)
    fig.text(.5, .035, f'Dashed line: pooled CP proportion among clustered neurons ({pooled:.1f}%).\n'
             f'{len(clustered)} clustered neurons; {len(units)-len(clustered)} excluded for insufficient transition coverage.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.10, right=.98, top=.82, bottom=.18)
    path = source / 'cluster_region_composition.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(summary.to_string())
    print(path)
