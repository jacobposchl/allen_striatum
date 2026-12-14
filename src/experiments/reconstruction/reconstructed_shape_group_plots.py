"""Observed response averages colored by session, animal, and cell type."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot_results(cfg,summary,curves,composition,diagnostics,output):
    fields = ['session','animal','cell_type']
    palettes = {
        'session':dict(zip(sorted(composition.loc[composition.field.eq('session'),'category'].unique()),plt.get_cmap('tab20').colors)),
        'animal':dict(zip(sorted(composition.loc[composition.field.eq('animal'),'category'].unique()),['#365C99','#B36332','#82559C','#27877E'])),
        'cell_type':{'D1':'#8E44AD','D2':'#15976E','Untagged':'#969fa9'},
    }
    rows = int(np.ceil(cfg.groups/4))
    for field in fields:
        fig,axes=plt.subplots(rows,4,figsize=(18,4*rows),sharex=True,sharey=True,squeeze=False)
        for ax,item in zip(axes.flat,summary.itertuples()):
            reference=curves[(curves.group==item.group)&curves.field.eq('all')&curves.representation.eq('reconstructed_shape')]
            ax.plot(reference.time_s,reference['mean'],color='black',linestyle='--',linewidth=1.8)
            selected=curves[(curves.group==item.group)&curves.field.eq(field)&curves.representation.eq('observed_shape')&
                            (curves.neurons>=cfg.minimum_neurons_per_curve)]
            for category,values in selected.groupby('category'):
                ax.plot(values.time_s,values['mean'],color=palettes[field][category],linewidth=1.8,alpha=.9)
            ax.axvline(0,color='.75',linewidth=.8)
            ax.set(title=f'Group {item.group} · {item.neurons} neurons\n{item.sessions} sessions · {item.animals} animals',
                   xlabel='Time from bout onset (s)',ylabel='Mean observed response shape')
            ax.spines[['top','right']].set_visible(False)
        for ax in axes.flat[len(summary):]:ax.set_visible(False)
        handles=[Line2D([],[],color=color,label=category,linewidth=2) for category,color in palettes[field].items()]
        handles.append(Line2D([],[],color='black',linestyle='--',label='Group reconstruction average'))
        fig.legend(handles=handles,loc='lower center',ncol=6 if field=='session' else 5,frameon=False)
        fig.suptitle(f'Observed response averages colored by {field.replace("_"," ")}\n'
                     'Groups defined by reconstructed shape; average trials first, then give each neuron equal weight within group',fontsize=16)
        fig.tight_layout(rect=(0,.09,1,.90))
        fig.savefig(output/f'observed_by_{field}.png',dpi=165);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(17,6),sharey=True,layout='constrained')
    for ax,field in zip(axes,fields):
        left=np.zeros(len(summary))
        for category,color in palettes[field].items():
            values=composition[(composition.field==field)&(composition.category==category)].set_index('group').fraction_of_group_neurons
            values=values.reindex(summary.group,fill_value=0).to_numpy()
            ax.barh(summary.group,values,left=left,color=color,label=category)
            left+=values
        ax.set(xlabel='Fraction of distinct neurons within group',title=field.replace('_',' ').capitalize(),
               yticks=summary.group,yticklabels=[f'G{row.group} · n={row.neurons}' for row in summary.itertuples()])
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3 if field=='session' else 2,fontsize=8,frameon=False)
    axes[0].invert_yaxis()
    fig.suptitle('Where each response-shape group comes from\nA neuron may occupy several groups; counts are distinct within each group',fontsize=16)
    fig.savefig(output/'group_metadata_composition.png',dpi=165);plt.close(fig)

    fig,axes=plt.subplots(rows,4,figsize=(18,4*rows),sharex=True,squeeze=False,layout='constrained')
    for ax,item in zip(axes.flat,summary.itertuples()):
        for representation,color,label in [('observed_hz','#237dad','Observed'),('reconstructed_hz','#df8327','Reconstructed')]:
            data=curves[(curves.group==item.group)&curves.field.eq('all')&curves.representation.eq(representation)]
            ax.plot(data.time_s,data['mean'],color=color,linewidth=2,label=label)
        ax.axvline(0,color='.75',linewidth=.8)
        ax.set(title=f'Group {item.group} · {item.neurons} neurons',xlabel='Time from bout onset (s)',ylabel='Mean firing rate (Hz)')
    for ax in axes.flat[len(summary):]:ax.set_visible(False)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('Group-average observed and reconstructed firing rates\nEqual-neuron averages; independent Hz axes; shapes were grouped without amplitude or baseline',fontsize=15)
    fig.savefig(output/'group_average_hz.png',dpi=165);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,field,title in zip(axes,['variance_explained','sampled_silhouette'],['Reconstructed-shape variance explained','Silhouette on a balanced sample']):
        ax.plot(diagnostics.groups,diagnostics[field],'o-',color='#237dad')
        ax.axvline(cfg.groups,color='.5',linestyle='--')
        ax.set(xlabel='Number of display groups',ylabel=title,xticks=diagnostics.groups)
    fig.suptitle('Grouping resolution is an analysis choice, not a count of biological cell types')
    fig.savefig(output/'group_count_diagnostics.png',dpi=165);plt.close(fig)
