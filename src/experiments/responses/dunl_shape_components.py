"""Pairwise views of six-dimensional response-shape embeddings."""
import hashlib
import itertools
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.dunl_shape_trial_overlays import draw as draw_overlays


def run(cfg):
    require_compute()
    from umap import UMAP
    source,output,cache=resolve(cfg.source),resolve(cfg.output),resolve(cfg.cache)
    source_cfg=OmegaConf.load(source/'config.yaml')
    overlay_cfg=OmegaConf.load(resolve(cfg.overlays)/'config.yaml')
    cfg.unit_filters=load_unit_filters()
    for saved in [source_cfg,overlay_cfg]:
        if OmegaConf.to_container(saved.unit_filters)!=OmegaConf.to_container(cfg.unit_filters):
            raise ValueError('Cached analysis uses incompatible unit eligibility')
        if saved.resolved.source_fingerprint!=source_cfg.resolved.source_fingerprint:
            raise ValueError('Overlay and UMAP source fingerprints differ')
    if cfg.components!=6:
        raise ValueError('This visualization is configured for six components')
    table=pd.read_csv(source/'trial_coordinates.csv')
    overlays=pd.read_csv(resolve(cfg.overlays)/'trial_overlays.csv')
    keys=['cache_row','unit_index','global_unit_id','recording_file','source_trial_row']
    extra=[name for name in overlays if name not in table]
    table['plot_row']=np.arange(len(table))
    table=table.merge(overlays[keys+extra],on=keys,how='left',validate='one_to_one').sort_values('plot_row').reset_index(drop=True)
    if table[extra].isna().any().any():
        # History may be missing legitimately; continuous recording/rate metadata may not.
        if table[['trial_mean_rate_hz','recording_time_min']].isna().any().any():
            raise ValueError('Missing trial overlay metadata')
    cached=np.load(resolve(cfg.reconstructions))
    if str(cached['fingerprint'])!=source_cfg.resolved.source_fingerprint:
        raise ValueError('Reconstruction fingerprint mismatch')
    rates=cached['rates'][table.cache_row.to_numpy()]
    features=rates-rates.mean(axis=1,keepdims=True)
    norms=np.linalg.norm(features,axis=1,keepdims=True)
    if not np.isfinite(features).all() or np.any(norms<=0):
        raise ValueError('Cannot embed nonfinite or flat response shapes')
    features/=norms
    settings=dict(n_components=int(cfg.components),n_neighbors=int(cfg.neighbors),min_dist=float(cfg.min_dist),
        n_epochs=int(cfg.epochs),random_state=int(cfg.seed),metric='euclidean',n_jobs=1)
    fingerprint=hashlib.sha256((str(cached['fingerprint'])+repr(settings)+'pca_full_v1').encode()+table.cache_row.to_numpy(np.int64).tobytes()).hexdigest()
    cache.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    cache_path=cache/'six_component_embeddings.npz'
    if cache_path.exists() and str(np.load(cache_path)['fingerprint'])==fingerprint:
        saved=np.load(cache_path)
        embedding,pca,variance,loadings=saved['umap'],saved['pca'],saved['variance'],saved['loadings']
        print('Loaded matching six-component embeddings.',flush=True)
    else:
        print(f'Fitting 6D UMAP to {len(table):,} unchanged trial shapes.',flush=True)
        embedding=UMAP(**settings).fit_transform(features)
        print('Fitting six-component PCA.',flush=True)
        principal=PCA(n_components=cfg.components,svd_solver='full')
        pca=principal.fit_transform(features)
        variance,loadings=principal.explained_variance_ratio_,principal.components_
        np.savez_compressed(cache_path,fingerprint=fingerprint,umap=embedding,pca=pca,variance=variance,loadings=loadings)
    if embedding.shape!=(len(table),6) or pca.shape!=(len(table),6) or not np.isfinite(embedding).all() or not np.isfinite(pca).all():
        raise ValueError('Invalid embedding coordinates')
    # Remove old two-dimensional projection columns to keep saved coordinates unambiguous.
    old=[c for c in table if c.startswith('umap_') or c in ['pc1','pc2']]
    table=table.drop(columns=old)
    for index in range(cfg.components):
        table[f'umap6_{index+1}']=embedding[:,index]
        table[f'pc{index+1}']=pca[:,index]
    table.drop(columns='plot_row').to_csv(output/'trial_coordinates.csv',index=False)
    pd.DataFrame(dict(component=np.arange(1,7),explained_variance_fraction=variance,
        cumulative_variance_fraction=np.cumsum(variance))).to_csv(output/'pca_variance.csv',index=False)
    pd.DataFrame(loadings.T,index=pd.Index(cached['times'],name='time_s'),columns=[f'pc{i+1}' for i in range(6)]).to_csv(output/'pca_temporal_loadings.csv')
    cfg.resolved=dict(source_fingerprint=str(cached['fingerprint']),embedding_fingerprint=fingerprint,
        trials=len(table),units=int(table.unit_index.nunique()),
        selection='Exactly the existing sampled held-out trial rows; no resampling',
        features='110-bin DUNL response curve with trial temporal mean removed and unit L2 norm; no biological metadata used for fitting',
        umap='One six-dimensional UMAP fit; plotted pairwise coordinate projections, not independent two-dimensional fits',
        pca='Six-component PCA of the same full response-shape feature matrix; full SVD; no per-time-bin variance scaling',
        pca_variance_fraction=variance.tolist(),pca_cumulative_variance=float(variance.sum()),
        overlays='Same per-trial firing-rate, recording-time, current-outcome and previous-three-outcome annotations',
        color='Pairwise overview: original early (0–1 s) minus late (2–5 s) normalized response; identical limits across methods',
        history_trials=int(overlay_cfg.history_trials))
    OmegaConf.save(cfg,output/'config.yaml')
    draw_pairs(table,embedding,pca,variance,cfg,output)
    overlay_settings=OmegaConf.create(dict(seed=cfg.seed,history_trials=overlay_cfg.history_trials))
    for first,second in [(1,2),(3,4),(5,6)]:
        draw_overlays(table,overlay_settings,output,(f'umap6_{first}',f'umap6_{second}'),
            (f'UMAP {first}',f'UMAP {second}'),f'umap_{first}_{second}_overlays.png')
        draw_overlays(table,overlay_settings,output,(f'pc{first}',f'pc{second}'),
            (f'PC{first} ({100*variance[first-1]:.1f}%)',f'PC{second} ({100*variance[second-1]:.1f}%)'),
            f'pca_{first}_{second}_overlays.png')
        print(f'Saved UMAP/PCA overlays for components {first}–{second}.',flush=True)
    print(f'PCA variance: {np.round(variance*100,2).tolist()}%; total {variance.sum()*100:.2f}%.',flush=True)


def draw_pairs(table,embedding,pca,variance,cfg,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9})
    order=np.random.default_rng(cfg.seed).permutation(len(table))
    contrast=table.early_minus_late.to_numpy()[order]
    limit=float(np.quantile(np.abs(contrast),.98))
    pairs=list(itertools.combinations(range(6),2))
    for name,coordinates in [('UMAP',embedding),('PCA',pca)]:
        fig,axes=plt.subplots(3,5,figsize=(15,8.6),layout='constrained')
        for ax,(first,second) in zip(axes.flat,pairs):
            points=ax.scatter(coordinates[order,first],coordinates[order,second],c=contrast,cmap='coolwarm',
                vmin=-limit,vmax=limit,s=2,linewidths=0,alpha=.75)
            label=lambda i:f'UMAP {i+1}' if name=='UMAP' else f'PC{i+1} ({100*variance[i]:.1f}%)'
            ax.set(xlabel=label(first),ylabel=label(second),xticks=[],yticks=[])
            ax.set_aspect('equal',adjustable='box')
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.colorbar(points,ax=axes,shrink=.75,pad=.01,label='Early − late normalized response',extend='both')
        fig.savefig(output/f'{name.lower()}_all_component_pairs.png',dpi=190);plt.close(fig)
