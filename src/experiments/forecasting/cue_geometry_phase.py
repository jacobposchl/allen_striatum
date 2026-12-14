"""Check cue-to-cue phase using cached continuous 32D states, separate from trial concatenation."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import read_trials


def run(cfg):
    source, output = Path(cfg.continuous_source), Path(cfg.output)
    settings = OmegaConf.load(source/'config.yaml')
    trial_settings = OmegaConf.load(Path(cfg.source)/'config.yaml')
    if settings.checkpoint_sha256 != trial_settings.checkpoint_sha256 or settings.source_identity != trial_settings.source_identity:
        raise ValueError('Continuous and trial features have different provenance')
    windows = pd.read_csv(source/'coordinates.csv')
    states = np.load(source/'cache/dynamic_latents.npy',mmap_mode='r')
    trials = pd.read_csv(Path(cfg.source)/'coordinates.csv')
    with Recording(settings.recording) as recording:
        if recording.identity != settings.source_identity:
            raise ValueError('Continuous feature recording identity differs')
        audit = read_trials(recording,float(recording.info['clock']['origin_s']))
    cues = audit.goCue_start_time.to_numpy()
    trial_ids = trials.stored_trial_index.to_numpy(int)
    trial_ids = trial_ids[trial_ids < len(cues)-1]
    phases = (np.arange(cfg.phase_bins)+.5)/cfg.phase_bins
    desired = cues[trial_ids,None]+phases[None,:]*(cues[trial_ids+1]-cues[trial_ids])[:,None]
    times = windows.time_s.to_numpy()
    supported = (desired[:,0]>=times[0]) & (desired[:,-1]<=times[-1])
    trial_ids,desired=trial_ids[supported],desired[supported]
    following = np.searchsorted(times,desired).clip(1,len(times)-1)
    preceding = following-1
    indices = np.where(abs(times[following]-desired)<abs(times[preceding]-desired),following,preceding)
    if np.max(abs(times[indices]-desired)) > settings.stride_s/2+1e-6:
        raise ValueError('Missing continuous states at a requested phase')
    values = np.asarray(states[indices],float)
    grand = values.mean(axis=(0,1))
    trial_effect = values.mean(axis=1)-grand
    phase_effect = values.mean(axis=0)-grand
    total = np.sum((values-grand)**2)
    trial_fraction = cfg.phase_bins*np.sum(trial_effect**2)/total
    phase_fraction = len(trial_ids)*np.sum(phase_effect**2)/total
    # Equal observations per trial and phase make these two main effects orthogonal.
    residual = values-grand-trial_effect[:,None,:]-phase_effect[None,:,:]
    residual_fraction = np.sum(residual**2)/total
    rng=np.random.default_rng(cfg.seed)
    null=[]
    for _ in range(cfg.phase_shift_repeats):
        shifts=rng.integers(cfg.phase_bins,size=len(trial_ids))
        rotated=values[np.arange(len(trial_ids))[:,None],(np.arange(cfg.phase_bins)[None,:]+shifts[:,None])%cfg.phase_bins]
        null.append(len(trial_ids)*np.sum((rotated.mean(axis=0)-grand)**2)/total)
    statistics=dict(trials=len(trial_ids),phase_bins=cfg.phase_bins,trial_mean_variance_fraction=trial_fraction,
                    phase_mean_variance_fraction=phase_fraction,residual_variance_fraction=residual_fraction,
                    phase_shift_reference_median=float(np.median(null)),
                    phase_shift_upper_tail_fraction=(1+np.sum(np.asarray(null)>=phase_fraction))/(1+len(null)),
                    max_alignment_error_s=float(np.max(abs(times[indices]-desired))))
    pd.DataFrame([statistics]).to_csv(output/'continuous_phase_summary.csv',index=False)
    pd.DataFrame(dict(phase_variance_fraction=null)).to_csv(output/'continuous_phase_shift_reference.csv',index=False)
    model=PCA(n_components=4).fit(states[::10])
    scores=model.transform(values.reshape(-1,32)).reshape(len(trial_ids),cfg.phase_bins,4)
    projected=windows[['umap_1','umap_2']].to_numpy()[indices]
    pd.DataFrame(dict(stored_trial_index=np.repeat(trial_ids,cfg.phase_bins),
                      phase=np.tile(phases,len(trial_ids)),continuous_row=indices.ravel(),
                      window_end_s=times[indices].ravel(),desired_end_s=desired.ravel(),
                      umap_1=projected[:,:,0].ravel(),umap_2=projected[:,:,1].ravel(),
                      pc1=scores[:,:,0].ravel(),pc2=scores[:,:,1].ravel())).to_csv(output/'continuous_phase_coordinates.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(17,5.7),constrained_layout=True)
    colors=np.tile(phases,len(trial_ids))
    order=rng.permutation(len(colors))
    flat=projected.reshape(-1,2)
    im=axes[0].scatter(flat[order,0],flat[order,1],c=colors[order],s=4,alpha=.7,cmap='twilight',vmin=0,vmax=1)
    axes[0].set(title='Cached continuous 32D UMAP',xlabel='UMAP 1',ylabel='UMAP 2',aspect='equal')
    flat=scores.reshape(-1,4)
    axes[1].scatter(flat[order,0],flat[order,1],c=colors[order],s=4,alpha=.5,cmap='twilight',vmin=0,vmax=1)
    mean=scores.mean(axis=0)
    axes[1].plot(mean[:,0],mean[:,1],color='black',linewidth=1.5)
    axes[1].scatter(mean[:,0],mean[:,1],c=phases,cmap='twilight',vmin=0,vmax=1,s=22,edgecolors='black',linewidths=.4)
    axes[1].set(title=f'Linear PCA · first two PCs: {model.explained_variance_ratio_[:2].sum():.1%}\nBlack line: phase means; no forced closure',xlabel='PC1',ylabel='PC2',aspect='equal')
    fig.colorbar(im,ax=axes[:2],orientation='horizontal',shrink=.7,pad=.08,label='Phase from current cue (0) to next cue (1)')
    axes[2].bar(range(3),[trial_fraction,phase_fraction,residual_fraction],color=['#759db7','#c07523','#b1b6bc'])
    axes[2].set(xticks=range(3),xticklabels=['Trial mean','Shared phase','Residual'],ylim=(0,1),ylabel='Fraction of original 32D variance',title='Balanced trial × phase variance decomposition')
    for i,value in enumerate([trial_fraction,phase_fraction,residual_fraction]):
        axes[2].text(i,value+.025,f'{value:.1%}',ha='center')
    for axis in axes:
        axis.spines[['top','right']].set_visible(False)
    fig.suptitle(f'Is there a shared trial-cycle ordering? · {len(trial_ids)} trials × {cfg.phase_bins} phase samples\n'
                 'One-second context states sampled by window end; cue-to-cue includes waiting and variable trial duration',fontsize=14)
    fig.savefig(output/'continuous_trial_phase.png',dpi=180,facecolor='white')
    plt.close(fig)
    OmegaConf.save(OmegaConf.create(dict(continuous_source=str(source),
        feature_sha256=sha256(source/'cache/dynamic_latents.npy'),
        definition=f'{cfg.phase_bins} equally spaced phase-bin centers per eligible cue-to-next-cue interval. Nearest cached 1-second context state by window-end time. No next cue means trial excluded.',
        interpretation='Descriptive balanced two-way sum-of-squares; trial mean includes slowly varying state and trial-specific differences. Cyclic-shift reference independently rotates phase labels within each trial; it is not a loop-topology test.'
    )),output/'continuous_phase_config.yaml')
    print(statistics,flush=True)
