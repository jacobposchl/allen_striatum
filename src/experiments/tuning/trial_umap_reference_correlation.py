"""Recolor existing unit-trial UMAP coordinates with condition-level correlations."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def run(embedding_cfg, psth_cfg, reference_id=598):
    output = Path(embedding_cfg.output)/'trial_level/embedding_clusters'
    original = pd.read_csv(output/'point_assignments.csv')
    correlations = pd.read_csv(Path(psth_cfg.output)/f'psth_reference_{reference_id}_row_order.csv')
    with np.load(Path(psth_cfg.output)/'cache/bout_onset_trial_psth.npz') as cache:
        offsets = cache['offsets_s']
    window = f'{offsets[0]:g} to +{offsets[-1]:g} s'
    suffix = '' if np.isclose(offsets[-1],1) else f'_minus1_to_plus{offsets[-1]:g}s'
    frame = original.merge(correlations[['condition','unit_id','correlation']],
                           on=['condition','unit_id'],how='left',validate='many_to_one',sort=False)
    pd.testing.assert_frame_equal(original,frame[original.columns])
    assert frame.cue_window_spike_count.gt(0).all()
    assert frame.correlation.dropna().between(-1,1).all()
    fig, axes = plt.subplots(2,2,figsize=(12,10))
    cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#bdbdbd')
    norm = Normalize(-1,1)
    rng = np.random.default_rng(embedding_cfg.seed)
    for condition,ax in zip(CONDITIONS,axes.ravel()):
        part = frame[frame.condition.eq(condition)]
        part = part.iloc[rng.permutation(len(part))]
        unavailable = part.correlation.isna()
        im = ax.scatter(part.umap_1,part.umap_2,c=np.ma.masked_invalid(part.correlation.to_numpy()),
                        cmap=cmap,norm=norm,s=3,alpha=.8,linewidths=0,plotnonfinite=True)
        ax.set(title=f'{condition.replace("_"," · ").upper()}\n{len(part):,} unit–trial points · {unavailable.sum():,} without correlation',
               xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
        ax.spines[['top','right']].set_visible(False)
        print(f'{condition}: {len(part)} points; {unavailable.sum()} unavailable ({part.loc[unavailable,"unit_id"].nunique()} neurons)')
    fig.suptitle(f'Time-varying neuron embeddings · correlation with MOp6b neuron {reference_id}\nBout-onset PSTHs: {window}',fontsize=16)
    fig.subplots_adjust(left=.05,right=.86,top=.88,bottom=.13,wspace=.08,hspace=.27)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.9,.27,.018,.47]),
                 label=f'Bout-onset PSTH correlation with neuron {reference_id} (Pearson r)')
    fig.text(.07,.035,'Same UMAP points and coordinates; zero-spike cue windows excluded. Gray = no available matched PSTH correlation.\n'
             'Color is one correlation per neuron and condition, repeated across its trial points; it is not a trial-specific correlation.\n'
             f'Correlates trial-averaged bout-onset responses over {window}, using matched bouts/trials for each neuron and reference.',fontsize=9)
    fig.savefig(output/f'trial_neuron_umap_reference_{reference_id}_correlation{suffix}.png',dpi=180)
    plt.close(fig)
    frame.to_csv(output/f'umap_reference_{reference_id}_correlations{suffix}.csv',index=False)
