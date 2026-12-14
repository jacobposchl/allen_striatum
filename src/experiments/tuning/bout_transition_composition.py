"""Describe anatomical and recorded genetic labels of peak-shifting neurons."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def run(source):
    source = Path(source)
    neurons = pd.read_csv(source/'psth_neuron_order.csv')
    visible = neurons.loc[neurons.included_in_figure].copy()
    highlighted = visible.loc[visible.highlighted_crossing]
    groups = [
        ('Earlier shift ≥600 ms', visible.loc[visible.earlier_shift_s >= .6-1e-7]),
        ('Earlier shift ≥500 ms', visible.loc[visible.earlier_shift_s >= .5-1e-7]),
        ('Yellow-highlighted neurons', highlighted),
        ('Other displayed neurons', visible.loc[~visible.highlighted_crossing]),
        ('All displayed neurons', visible),
    ]
    assert len(highlighted) + len(groups[3][1]) == len(visible)
    categories = [('Anatomical region', 'ccf_acronym', ['CP', 'ACB'], ['#c79718','#344d65']),
                  ('Recorded genetic label', 'label', ['D1', 'D2', 'Unlabeled'], ['#803494','#07853d','#bdbdbd'])]
    rows = []
    fig, axes = plt.subplots(1,2,figsize=(14,5.5),sharey=True)
    for ax, (title, field, levels, colors) in zip(axes,categories):
        for row, (name, group) in enumerate(groups):
            counts = group[field].value_counts().reindex(levels,fill_value=0)
            assert counts.sum() == len(group)
            left=0
            for level, color in zip(levels, colors):
                count=int(counts[level]); percentage=100*count/len(group)
                ax.barh(row,percentage,left=left,height=.65,color=color)
                if percentage >= 9:
                    ax.text(left+percentage/2,row,f'{count}\n{percentage:.0f}%',ha='center',va='center',
                            color='black' if color in ['#c79718','#bdbdbd'] else 'white',fontsize=10)
                rows.append(dict(group=name,n=len(group),field=field,category=level,count=count,percent=percentage))
                left+=percentage
        ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100])
        ax.set_xlabel('Percentage of neurons in group')
        ax.set_title(title,fontsize=14,pad=14)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.legend(handles=[Patch(color=color,label=level) for level,color in zip(levels,colors)],
                  loc='upper center',bbox_to_anchor=(.5,-.15),ncol=len(levels),frameon=False)
    axes[0].set_yticks(np.arange(len(groups)), [f'{name} (n={len(group)})' for name,group in groups])
    axes[0].invert_yaxis()
    fig.suptitle('December 10 · Makeup of neurons with earlier offset-relative peaks',fontsize=16)
    fig.subplots_adjust(left=.25,right=.985,top=.83,bottom=.21,wspace=.14)
    fig.savefig(source/'peak_shift_anatomy_genetics.png',dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(source/'peak_shift_composition.csv',index=False)
    joint = pd.crosstab(highlighted.ccf_acronym,highlighted.label).reindex(index=['CP','ACB'],columns=['D1','D2','Unlabeled'],fill_value=0)
    joint.to_csv(source/'highlighted_region_by_genetic_label.csv')
    notes=[
        'Groups use the171 displayed neurons with mean firing rate >=0.5 spikes/s across both trial groups over -1 to+3s.',
        'Yellow group: original +/-0.5s peaks cross from after to before offset with >=200ms earlier shift.',
        'Magnitude groups include all ties at >=600ms and >=500ms; these overlap and are not independent samples.',
        'Counts refer to recorded units and recorded D1/D2 labels. Unlabeled does not establish a separate cell type.',
        'Comparisons are descriptive, with no inferential enrichment test. Rank and highlighting use the same trials as the PSTHs.',
        f'Highlighted units: {len(highlighted)}; decoder labels: {highlighted.decoder_label.value_counts().to_dict()}.',
        f'Highlighted D/V coordinate median={highlighted.ccf_dv.median():.0f}um; range={highlighted.ccf_dv.min():.0f}-{highlighted.ccf_dv.max():.0f}um.',
        f'Other displayed D/V coordinate median={groups[3][1].ccf_dv.median():.0f}um.',
    ]
    (source/'composition_methods.txt').write_text('\n'.join(notes)+'\n')
    print(pd.DataFrame(rows).to_string(index=False))
    print('\nHighlighted joint counts:\n'+joint.to_string())
    print(source/'peak_shift_anatomy_genetics.png')
