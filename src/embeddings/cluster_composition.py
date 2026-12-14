"""Descriptive six-cluster composition and session-stratified permutation checks."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal


def run(folder):
    folder = Path(folder)
    units = pd.read_csv(folder/'ordered_units.csv', dtype={'animal': str})
    output = folder/'cluster_composition'
    output.mkdir(exist_ok=True)
    group = units.display_group.to_numpy(int)-1
    if not np.array_equal(np.unique(group), np.arange(6)) or units[['recording_id','source_unit_row']].duplicated().any():
        raise ValueError('Expected six groups of unique neurons')
    tables = {field: pd.crosstab(units.display_group, units[field]) for field in
              ['label', 'ccf_acronym', 'animal', 'session_label']}
    summary = tables['label'].rename(columns={'Unlabeled': 'untagged'}).copy()
    summary['n_units'] = summary.sum(axis=1)
    for label in ['D1', 'D2', 'untagged']:
        summary[label+'_percent'] = summary[label]/summary.n_units*100
    for region in ['CP', 'ACB']:
        summary[region] = tables['ccf_acronym'][region]
    summary['ACB_percent'] = summary.ACB/summary.n_units*100
    summary['animals'] = units.groupby('display_group').animal.nunique()
    summary['sessions'] = units.groupby('display_group').recording_id.nunique()
    rates = units.groupby('display_group').sampled_firing_rate_hz
    summary['rate_median_hz'] = rates.median()
    summary['rate_q25_hz'] = rates.quantile(.25)
    summary['rate_q75_hz'] = rates.quantile(.75)
    summary['rate_mean_hz'] = rates.mean()
    summary.to_csv(output/'cluster_summary.csv')
    for name, table in tables.items():
        table.to_csv(output/(name+'_counts.csv'))

    rng = np.random.default_rng(0)
    permutations = 9999
    session_strata = list(units.groupby('recording_id', sort=False).indices.values())
    animal_strata = list(units.groupby('animal', sort=False).indices.values())
    n = len(units)
    metrics = []
    for field, table in tables.items():
        labels = pd.Categorical(units[field], categories=table.columns).codes
        n_labels = len(table.columns)
        observed = table.to_numpy()
        chi, _, _, expected = chi2_contingency(observed, correction=False)
        v = np.sqrt(chi/(n*min(5, n_labels-1)))
        phi_corrected = max(0, chi/n-(n_labels-1)*5/(n-1))
        denominator = min(6-25/(n-1)-1, n_labels-(n_labels-1)**2/(n-1)-1)
        corrected_v = np.sqrt(phi_corrected/denominator)
        pools = [(np.arange(n),)]
        names = ['global']
        if field in ['label', 'ccf_acronym']:
            pools.append(session_strata); names.append('within_session')
        if field == 'session_label':
            pools.append(animal_strata); names.append('within_animal')
        for strata, null_name in zip(pools, names):
            exceed = 0
            # Cell-type post-hoc: max over all 6×3 cells controls selection of G2.
            observed_residual = (observed-expected)/np.sqrt(expected)
            max_exceed = np.zeros_like(observed, dtype=int)
            for _ in range(permutations):
                shuffled = labels.copy()
                for indices in strata:
                    shuffled[indices] = rng.permutation(labels[indices])
                counts = np.bincount(group*n_labels+shuffled, minlength=6*n_labels).reshape(6,n_labels)
                statistic = np.sum((counts-expected)**2/expected)
                exceed += statistic >= chi-1e-12
                if field == 'label':
                    maximum = np.max(np.abs((counts-expected)/np.sqrt(expected)))
                    max_exceed += maximum >= np.abs(observed_residual)-1e-12
            metrics.append(dict(annotation=field, null=null_name, chi_square=chi, cramers_v=v,
                                bias_corrected_cramers_v=corrected_v,
                                permutation_p=(exceed+1)/(permutations+1), permutations=permutations))
            if field == 'label':
                pd.DataFrame((max_exceed+1)/(permutations+1), index=table.index, columns=table.columns).to_csv(
                    output/f'cell_type_max_stat_adjusted_p_{null_name}.csv')
    pd.DataFrame(metrics).to_csv(output/'categorical_associations.csv', index=False)
    log_rate = np.log10(units.sampled_firing_rate_hz.to_numpy())
    fitted = pd.Series(log_rate).groupby(group).transform('mean').to_numpy()
    r_squared = 1-np.sum((log_rate-fitted)**2)/np.sum((log_rate-log_rate.mean())**2)
    h, p = kruskal(*[log_rate[group==g] for g in range(6)])
    rate_stats = pd.DataFrame([dict(log_rate_r_squared=r_squared, kruskal_h=h,
                                   kruskal_p_descriptive=p, epsilon_squared=max(0,(h-5)/(n-6)))])
    rate_stats.to_csv(output/'firing_rate_association.csv', index=False)
    plot(units, tables, summary, output)
    print(summary.round(3).to_string(), flush=True)
    print(pd.DataFrame(metrics).round(5).to_string(index=False), flush=True)
    print(rate_stats.to_string(index=False), flush=True)
    print('Exploratory neuron-level associations; no independent-animal population inference.', flush=True)


def plot(units, tables, summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    fig, axes = plt.subplots(3, 2, figsize=(18, 16))
    x = np.arange(1,7)
    cell_colors = {'D1':'#2378B5','D2':'#E58928','Unlabeled':'#C8CDD3'}
    ax = axes[0,0]; bottom = np.zeros(6)
    for label, color in cell_colors.items():
        values = tables['label'][label].to_numpy()
        ax.bar(x, values, bottom=bottom, color=color, label='Untagged' if label=='Unlabeled' else label)
        for g, lo, count in zip(x,bottom,values):
            if count >= 12:
                ax.text(g,lo+count/2,str(count),ha='center',va='center',fontsize=10)
        bottom += values
    ax.set(title='Cell-type counts', ylabel='Number of neurons')
    ax.legend(frameon=False,ncol=3,loc='upper right')
    ax.set_ylim(0,bottom.max()*1.18)
    ax = axes[0,1]; bottom = np.zeros(6)
    for region,color in [('ACB','#9467BD'),('CP','#449674')]:
        values = tables['ccf_acronym'][region].to_numpy()/summary.n_units.to_numpy()*100
        ax.bar(x,values,bottom=bottom,color=color,label=region)
        for g,lo,pct in zip(x,bottom,values):
            ax.text(g,lo+pct/2,f'{pct:.1f}%',ha='center',va='center',fontsize=10,color='white')
        bottom += values
    ax.axhline(units.ccf_acronym.eq('ACB').mean()*100,color='#202D3A',ls='--',lw=1.2,
               label='Overall ACB fraction')
    ax.set(title='CP / ACB composition',ylabel='Within-cluster proportion (%)',ylim=(0,112))
    ax.legend(frameon=False,ncol=3,fontsize=9,loc='upper right')
    ax = axes[1,0]; bottom = np.zeros(6)
    palette=['#365C99','#B36332','#82559C','#27877E']
    for animal,color in zip(tables['animal'].columns,palette):
        values=tables['animal'][animal].to_numpy()/summary.n_units.to_numpy()*100
        ax.bar(x,values,bottom=bottom,color=color,label=animal)
        bottom+=values
    ax.set(title='Animal composition',ylabel='Within-cluster proportion (%)',ylim=(0,116))
    ax.legend(frameon=False,ncol=4,fontsize=9,loc='upper right')
    ax = axes[1,1]
    observed=tables['session_label'].to_numpy()
    expected=observed.sum(1)[:,None]*observed.sum(0)[None,:]/observed.sum()
    enrichment=np.log2(observed/expected)
    limit=max(1,float(np.abs(enrichment).max()))
    im=ax.imshow(enrichment,cmap='RdBu_r',norm=TwoSlopeNorm(vcenter=0,vmin=-limit,vmax=limit),aspect='auto')
    for i in range(6):
        for j in range(observed.shape[1]):
            ax.text(j,i,str(observed[i,j]),ha='center',va='center',fontsize=9,
                    color='white' if abs(enrichment[i,j])>limit*.6 else '#202D3A')
    ax.set(title='Session enrichment (numbers = unit counts)',yticks=np.arange(6),yticklabels=[f'G{i}' for i in x])
    ax.set_xticks(np.arange(10),labels=[s[:10] for s in tables['session_label'].columns],rotation=55,ha='right')
    fig.colorbar(im,ax=ax,fraction=.035,pad=.025,label='log₂(observed / expected)')
    ax=axes[2,0]
    values=[units.loc[units.display_group.eq(g),'sampled_firing_rate_hz'].to_numpy() for g in x]
    boxes=ax.boxplot(values,positions=x,widths=.5,showfliers=False,patch_artist=True)
    for b in boxes['boxes']: b.set(facecolor='#D7E5EF')
    rng=np.random.default_rng(0)
    for g,rate in zip(x,values):
        ax.scatter(g+rng.uniform(-.18,.18,len(rate)),rate,s=8,alpha=.28,color='#2378B5',linewidths=0)
    ax.set_yscale('log');ax.set_yticks([2,5,10,20,50],labels=['2','5','10','20','50']);ax.minorticks_off()
    ax.set(title='Firing-rate distributions (all neurons shown)',ylabel='Mean firing rate (Hz; log scale)')
    ax=axes[2,1]
    observed=tables['label'][['D1','D2','Unlabeled']].to_numpy()
    expected=observed.sum(1)[:,None]*observed.sum(0)[None,:]/observed.sum()
    ratio=observed/expected;enrichment=np.log2(ratio);limit=max(1,float(np.abs(enrichment).max()))
    im=ax.imshow(enrichment,cmap='RdBu_r',norm=TwoSlopeNorm(vcenter=0,vmin=-limit,vmax=limit),aspect='auto')
    for i in range(6):
        for j in range(3):
            ax.text(j,i,f'{ratio[i,j]:.2f}×',ha='center',va='center',fontsize=12,
                    color='white' if abs(enrichment[i,j])>limit*.6 else '#202D3A')
    ax.set(title='Cell-type enrichment relative to cohort',xticks=[0,1,2],xticklabels=['D1','D2','Untagged'],
           yticks=np.arange(6),yticklabels=[f'G{i}' for i in x])
    fig.colorbar(im,ax=ax,fraction=.035,pad=.025,label='log₂(observed / expected)')
    for ax in [axes[0,0],axes[0,1],axes[1,0],axes[2,0]]:
        ax.set_xticks(x,labels=[f'G{i}' for i in x]);ax.spines[['top','right']].set_visible(False)
    for ax in axes.flat: ax.title.set_fontweight('bold')
    fig.suptitle('What distinguishes the six rate-regressed Ward groups?',fontsize=22,weight='bold',y=.975)
    fig.text(.5,.945,'1,012 CP/ACB neurons · April 8 excluded · same six clusters used in the response plots',ha='center',fontsize=13)
    fig.text(.065,.025,'Enrichment compares counts with independence expectations, preserving cluster and annotation totals. All groups contain all four animals and ten sessions.\n'
             'Firing rate is measured over sampled behavior windows. These are exploratory within-cohort associations; cluster labels are not biological cell classes.',
             fontsize=11,color='#526171')
    fig.subplots_adjust(left=.065,right=.95,top=.90,bottom=.10,hspace=.48,wspace=.28)
    fig.savefig(output/'cluster_composition.png',dpi=180,facecolor='white')
    plt.close(fig)
