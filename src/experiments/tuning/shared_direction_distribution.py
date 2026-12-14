"""Neuron-weighted distributions along the saved common embedding direction."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def run(cfg):
    output=Path(cfg.output)/'pooled'
    points=pd.read_csv(output/'shared_direction_point_scores.csv')
    assert points.shared_direction_score.notna().all()
    assert not points.duplicated(['condition','unit_id','stored_trial_index']).any()
    for column in ['region','cell_label']:
        assert points.groupby('unit_id')[column].nunique().eq(1).all()
    condition=points.groupby(['condition','unit_id'],as_index=False).agg(
        axis_score=('shared_direction_score','mean'),
        trial_score_sd=('shared_direction_score','std'),
        trials=('stored_trial_index','nunique'),region=('region','first'),cell_label=('cell_label','first'))
    neurons=condition.groupby('unit_id',as_index=False).agg(
        axis_score=('axis_score','mean'),conditions=('condition','nunique'),
        trials=('trials','sum'),region=('region','first'),cell_label=('cell_label','first'))
    assert len(neurons)==points.unit_id.nunique()
    assert not neurons.unit_id.duplicated().any()
    # A common bin width keeps the five distributions directly comparable.
    low=min(condition.axis_score.min(),neurons.axis_score.min())
    high=max(condition.axis_score.max(),neurons.axis_score.max())
    pad=.04*(high-low)
    edges=np.linspace(low-pad,high+pad,25)
    fig=plt.figure(figsize=(13,11))
    grid=fig.add_gridspec(3,2,height_ratios=[1.3,1,1],left=.09,right=.97,top=.88,bottom=.17,hspace=.5,wspace=.25)
    axes=[fig.add_subplot(grid[0,:])]+[fig.add_subplot(grid[r,c]) for r,c in [(1,0),(1,1),(2,0),(2,1)]]
    rng=np.random.default_rng(cfg.seed)
    summaries=[]
    for label,frame,ax in [('All conditions · one value per neuron',neurons,axes[0])]+[(c,condition[condition.condition.eq(c)],a) for c,a in zip(CONDITIONS,axes[1:])]:
        score=frame.axis_score.to_numpy()
        hist,_,_=ax.hist(score,bins=edges,color='#78a6c7',edgecolor='white',linewidth=.6)
        height=max(hist.max(),1)
        jitter=rng.uniform(-.13*height,-.035*height,len(frame))
        colors=frame.cell_label.map({'D1':'#7b3294','D2':'#008837','Unlabeled':'#bdbdbd'})
        assert colors.notna().all()
        ax.scatter(score,jitter,c=colors,s=12,alpha=.75,linewidths=0,clip_on=False)
        ax.axhline(0,color='#666666',lw=.7)
        median=float(np.median(score))
        ax.axvline(median,color='#333333',ls='--',lw=1,label=f'Median {median:.2f}')
        title=label if label.startswith('All') else label.replace('_',' · ').upper()
        ax.set(title=f'{title} · {len(frame)} neurons',xlim=(edges[0],edges[-1]),ylim=(-.16*height,1.14*height),
               xlabel='Position along shared direction (higher → more 598-like predicted response)',ylabel='Neuron count')
        ax.set_yticks([v for v in ax.get_yticks() if v>=0 and v<=1.14*height])
        ax.legend(frameon=False,loc='upper left',fontsize=9)
        ax.spines[['top','right']].set_visible(False)
        q=np.quantile(score,[0,.25,.5,.75,1])
        summaries.append(dict(condition=label,neurons=len(frame),minimum=q[0],q25=q[1],median=q[2],q75=q[3],maximum=q[4]))
    fig.suptitle('Where neurons lie along the shared embedding direction',fontsize=19)
    fig.legend(handles=[Patch(facecolor='#7b3294',label='D1'),Patch(facecolor='#008837',label='D2'),
                        Patch(facecolor='#bdbdbd',label='Unlabeled')],
               loc='upper center',bbox_to_anchor=(.5,.945),ncol=3,frameon=False,title='Dots below each histogram: one neuron each')
    available=neurons.conditions.value_counts().sort_index()
    availability=', '.join(f'{count} with {n}/4' for n,count in available.items())
    fig.text(.09,.045,'Within each condition: average each neuron’s trial-embedding scores. Top panel: equal-weight mean across its available conditions.\n'
             f'Condition availability: {availability}. Only original UMAP points; zero-spike cue windows excluded.\n'
             'All neurons have equal histogram weight. Same bins and axis across panels; dots are vertically jittered only for visibility.\n'
             'Saved pooled direction fitted to −1 to +3 s PSTH correlation with neuron 598. Axis scores are projections, not measured correlations.',fontsize=10)
    fig.savefig(output/'neuron_shared_direction_distribution.png',dpi=180);plt.close(fig)
    neurons.to_csv(output/'neuron_shared_direction_positions.csv',index=False)
    condition.to_csv(output/'neuron_condition_shared_direction_positions.csv',index=False)
    pd.DataFrame(summaries).to_csv(output/'neuron_direction_distribution_summary.csv',index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print('Condition availability:',availability)
