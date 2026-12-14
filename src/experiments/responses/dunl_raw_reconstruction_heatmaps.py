"""Unnormalized spike-count/rate heatmaps paired with all-bin DUNL reconstructions."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters


def rebin_counts(values,factor):
    if factor<1 or values.shape[1]%factor:
        raise ValueError('Display bins must exactly tile the response window')
    return values.reshape(len(values),values.shape[1]//factor,factor).sum(axis=2)


def run(cfg):
    require_compute()
    source,output=resolve(cfg.source),resolve(cfg.output)
    source_cfg=OmegaConf.load(source/'config.yaml')
    cfg.unit_filters=load_unit_filters()
    for path in [source,resolve(cfg.flexibility)]:
        if OmegaConf.to_container(OmegaConf.load(path/'config.yaml').unit_filters)!=OmegaConf.to_container(cfg.unit_filters):
            raise ValueError(f'Incompatible unit eligibility in {path}')
    saved=np.load(resolve(cfg.reconstructions))
    if str(saved['fingerprint'])!=source_cfg.resolved.source_fingerprint:
        raise ValueError('Reconstruction fingerprint mismatch')
    units=pd.read_csv(resolve(cfg.flexibility)/'ranked_neurons.csv').set_index('unit_index')
    requested=list(cfg.examples)
    if len(set(requested))!=len(requested) or not set(requested)<=set(units.index):
        raise ValueError('Example neuron IDs must be unique and present in the source cohort')
    examples=units.loc[requested].reset_index()
    meta=pd.read_csv(source/'trial_shapes.csv')
    meta['cache_row']=np.arange(len(meta))
    meta=meta[meta.split.eq('test') & meta.unit_index.isin(requested)].copy()
    meta=meta.sort_values(['unit_index','goCue_start_time','source_trial_row'])
    counts=saved['counts'][meta.cache_row.to_numpy()]
    reconstructed=saved['rates'][meta.cache_row.to_numpy()]
    if not np.isfinite(reconstructed).all() or np.any(reconstructed<0):
        raise ValueError('Expected finite, nonnegative reconstructed counts')
    np.testing.assert_array_equal(counts.sum(axis=1),meta.spike_count)
    times=saved['times']
    native_bin=float(np.median(np.diff(times)))
    edges=[float(times[0]-native_bin/2),float(times[-1]+native_bin/2)]
    output.mkdir(parents=True,exist_ok=True)
    meta['display_trial']=meta.groupby('unit_index').cumcount()+1
    meta['raw_trial_mean_hz']=counts.mean(axis=1)/native_bin
    meta['reconstructed_trial_mean_hz']=reconstructed.mean(axis=1)/native_bin
    meta[['unit_index','display_trial','source_trial_row','goCue_start_time','cache_row',
          'raw_trial_mean_hz','reconstructed_trial_mean_hz']].to_csv(output/'displayed_trials.csv',index=False)
    examples[['unit_index','global_unit_id','recording_file','animal','label','ccf_acronym','decoder_label',
              'mean_rate_hz','variability_rank']].to_csv(output/'example_neurons.csv',index=False)
    cfg.resolved=dict(source_fingerprint=str(saved['fingerprint']),native_bin_s=native_bin,window_s=edges,
        raw='Observed spike counts divided by bin duration; no smoothing, baseline subtraction or trial normalization',
        reconstruction='Cached frozen DUNL expected counts divided by bin duration; all bins visible during inference on held-out trials',
        order='All held-out trials for each example, chronological by go cue; identical order in raw and reconstruction; zero-spike trials retained',
        color_scale=f'One shared linear Hz scale per raw/reconstruction pair, zero to pooled {cfg.color_percentile}th percentile; upper-tail saturation explicitly recorded',
        rebin='Sum adjacent raw and expected count bins; then divide by display-bin duration; no temporal smoothing',
        selection=cfg.selection)
    OmegaConf.save(cfg,output/'config.yaml')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    summaries=[]
    for bin_ms in cfg.display_bin_ms:
        factor=int(round(bin_ms/(1000*native_bin)))
        if not np.isclose(factor*native_bin*1000,bin_ms):
            raise ValueError('Display bin is not an integer multiple of native bins')
        raw=rebin_counts(counts,factor)/(native_bin*factor)
        fit=rebin_counts(reconstructed,factor)/(native_bin*factor)
        for region,selected in examples.groupby('ccf_acronym',sort=False):
            fig,axes=plt.subplots(len(selected),2,figsize=(11,3.1*len(selected)),squeeze=False,
                layout='constrained',sharex=True)
            for row,neuron in enumerate(selected.itertuples()):
                take=meta.unit_index.eq(neuron.unit_index).to_numpy()
                observed,predicted=raw[take],fit[take]
                vmax=float(np.percentile(np.r_[observed.ravel(),predicted.ravel()],cfg.color_percentile))
                vmax=max(vmax,1.)
                n=len(observed)
                summary=dict(unit_index=neuron.unit_index,region=region,label=neuron.label,trials=n,bin_ms=bin_ms,
                    color_max_hz=vmax,raw_saturated_fraction=float((observed>vmax).mean()),
                    reconstructed_saturated_fraction=float((predicted>vmax).mean()),
                    raw_mean_hz=float(observed.mean()),reconstructed_mean_hz=float(predicted.mean()),
                    trial_average_curve_correlation=float(np.corrcoef(observed.mean(axis=0),predicted.mean(axis=0))[0,1]))
                summaries.append(summary)
                for column,(values,name) in enumerate([(observed,'Raw'),(predicted,'DUNL reconstruction')]):
                    ax=axes[row,column]
                    im=ax.imshow(values,origin='upper',aspect='auto',interpolation='nearest',cmap='magma',
                        vmin=0,vmax=vmax,extent=[*edges,n+.5,.5])
                    ax.axvline(0,color='white',lw=.7,ls=':')
                    ax.set_title(f'#{neuron.unit_index} · {neuron.label.replace("Unlabeled","Untagged")} · {region} — {name}',fontsize=10)
                    ax.set(xticks=np.arange(0,6))
                    if column==0:
                        ticks=[1,*range(20,n+1,20)]
                        ax.set(yticks=ticks,ylabel='Test trial (chronological)')
                    else:
                        ax.set_yticks([])
                    if row==len(selected)-1:
                        ax.set_xlabel('Time from go cue (s)')
                bar=fig.colorbar(im,ax=axes[row,:],pad=.015,shrink=.9,label='Hz',extend='max')
                bar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            fig.savefig(output/f'{region.lower()}_raw_vs_dunl_{bin_ms}ms.png',dpi=190,bbox_inches='tight',pad_inches=.08);plt.close(fig)
            print(f'Saved {region} raw/reconstruction heatmaps, {bin_ms} ms bins.',flush=True)
    pd.DataFrame(summaries).to_csv(output/'heatmap_summary.csv',index=False)
    print(pd.DataFrame(summaries).query('bin_ms==50')[['unit_index','region','label','trials','raw_mean_hz',
        'reconstructed_mean_hz','trial_average_curve_correlation']].to_string(index=False),flush=True)
