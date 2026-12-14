"""Order cached bout-onset PSTHs by trial-averaged embedding principal-component scores."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.trial_embedding_clusters import load_embeddings


def run(cfg, psth_cfg, component=1):
    if component not in (1, 2):
        raise ValueError("Choose PC1 or PC2")
    key = f"pc{component}"
    mean_key = f"mean_{key}"
    label = key.upper()
    embedding_cfg = OmegaConf.load(cfg.embedding_config)
    source = Path(embedding_cfg.source)
    output = Path(psth_cfg.output)
    original = pd.read_csv(Path(embedding_cfg.output)/'trial_level/embedding_clusters/pca_point_coordinates.csv')
    fit_vectors, _, _ = load_embeddings(source, original)
    units = pd.read_csv(output/'units.csv')
    support = pd.read_csv(output/'psth_unit_support.csv')
    selected = pd.read_csv(output/'psth_selected_unit_bouts.csv')
    selected = selected[['condition','unit_id','trial_index']].drop_duplicates().rename(columns={'trial_index':'stored_trial_index'})
    trials = pd.read_csv(source/'trials.csv')
    source_units = pd.read_csv(source/'units.csv')
    ti = pd.Series(np.arange(len(trials)), index=trials.stored_trial_index).loc[selected.stored_trial_index].to_numpy()
    ui = pd.Series(np.arange(len(source_units)), index=source_units.id).loc[selected.unit_id].to_numpy()
    selected['cue_time_s'] = trials.goCue_start_time.to_numpy()[ti]
    with np.load(source/'cache/behavior_controls.npz') as data:
        selected['cue_window_spike_count'] = data['rates'][ti,:,ui].sum(1)
    selected = selected[selected.cue_window_spike_count.gt(0)].reset_index(drop=True)
    vectors, _, _ = load_embeddings(source, selected)
    with np.load(output/'cache/bout_onset_trial_psth.npz') as data:
        values, offsets = data['row_zscore'], data['offsets_s']
    fig, axes = plt.subplots(2,2,figsize=(14,11),sharex=True)
    names = ['CP','ACB','D1','D2','Unlabeled']
    colors = ['#c99419','#334b62','#7b3294','#008837','#bdbdbd']
    row_tables = []
    with threadpool_limits(limits=cfg.cpu_threads):
        for c, (condition, ax) in enumerate(zip(CONDITIONS,axes.ravel())):
            model = PCA(n_components=2,svd_solver='full').fit(fit_vectors[original.condition.eq(condition)])
            reproduced = model.transform(fit_vectors[original.condition.eq(condition)])[:,component-1]
            # Float32 fit_transform and transform differ slightly in rounding.
            np.testing.assert_allclose(reproduced, original.loc[original.condition.eq(condition),key],atol=1e-4)
            mask = selected.condition.eq(condition)
            selected.loc[mask,key] = model.transform(vectors[mask])[:,component-1]
            means = selected[mask].groupby('unit_id').agg(**{mean_key:(key,'mean'), 'embedding_trials':(key,'size')})
            part = support[support.condition.eq(condition)].merge(means,on='unit_id',how='left')
            part = part.sort_values([mean_key,'unit_id'],na_position='last').reset_index(drop=True)
            part['row_rank'] = np.arange(1,len(part)+1)
            row_tables.append(part)
            ids = part.unit_index.to_numpy()
            np.testing.assert_array_equal(part.unit_id,units.iloc[ids].id)
            assert np.isfinite(values[c,ids]).all()
            assert part[mean_key].dropna().is_monotonic_increasing
            im = ax.imshow(values[c,ids],aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-2.5,vmax=2.5,
                           extent=[offsets[0]-.025,offsets[-1]+.025,len(ids),0])
            for x,column,labels,palette in [(-.08,'ccf_acronym',names[:2],colors[:2]),(-.045,'label',names[2:],colors[2:])]:
                codes = units.iloc[ids][column].map({label:i for i,label in enumerate(labels)})
                assert codes.notna().all()
                strip = ax.inset_axes([x,0,.025,1])
                strip.imshow(codes.to_numpy()[:,None],aspect='auto',interpolation='nearest',cmap=ListedColormap(palette),vmin=-.5,vmax=len(labels)-.5)
                strip.set_axis_off()
            missing = int(part[mean_key].isna().sum())
            if missing:
                ax.axhline(len(part)-missing,color='black',lw=1)
            ax.axvline(0,color='black',ls='--',lw=.8)
            ticks = np.array([0,len(ids)//2,len(ids)-1])
            ax.set(yticks=ticks+.5,yticklabels=ticks+1,xlim=(-1,1),xticks=[-1,-.5,0,.5,1],
                   xlabel='Time from licking-bout onset (s)',ylabel=f'Neuron rank · mean {label} low → high',
                   title=f'{condition.replace("_"," · ").upper()}\n{len(ids)} neurons · {missing} without {label}')
            ax.tick_params(axis='y',pad=40,length=0)
            print(f'{condition}: {len(ids)} rows; {missing} missing scores')
    fig.suptitle(f'Licking-bout onset PSTHs · neurons ordered by embedding {label}',fontsize=18)
    fig.legend(handles=[Patch(facecolor=color,label=name) for name,color in zip(names,colors)],
               loc='upper center',bbox_to_anchor=(.5,.95),ncol=5,frameon=False)
    fig.subplots_adjust(left=.14,right=.87,top=.86,bottom=.15,hspace=.3,wspace=.4)
    fig.colorbar(im,cax=fig.add_axes([.91,.26,.017,.48]),label='Within-row z-score of trial-averaged firing rate',extend='both')
    fig.text(.09,.045,'Same PSTH responses and contributing trials; only row order changes. Region and D1/D2 labels remain aligned.\n'
             f'Order: mean {label} over each neuron’s contributing trials with nonzero cue-window spikes; low at top, high at bottom.\n'
             'Uses the preceding per-condition PCA axes. No cluster boundaries. Rows without a usable score go last.\n'
             '50-ms bins; 150-ms smoothing; equal trial weighting. Row z-scores are across time, not relative to baseline.',fontsize=10)
    fig.savefig(output/f'bout_onset_trial_psth_{key}_order.png',dpi=180)
    plt.close(fig)
    pd.concat(row_tables).to_csv(output/f'psth_{key}_row_order.csv',index=False)
