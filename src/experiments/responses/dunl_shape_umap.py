"""Shape-only trial UMAP, response atlas, biological overlays, and projection checks."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters


def map_axes(ax, title):
    ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)


def landmarks(embedding, number):
    # Sample map locations for illustration, without defining clusters.
    start = np.argmin(((embedding-np.median(embedding, axis=0))**2).sum(axis=1))
    nearest = NearestNeighbors(n_neighbors=30).fit(embedding).kneighbors()[0][:, -1]
    dense = nearest <= np.quantile(nearest, .9)
    selected, distance = [], np.full(len(embedding), np.inf)
    for i in range(number):
        index = start if i == 0 else np.argmax(np.where(dense, distance, -1))
        selected.append(index)
        distance = np.minimum(distance, ((embedding-embedding[index])**2).sum(axis=1))
    return np.asarray(selected)


def draw(cfg, table, normalized, times, embedding, alternatives, pca, variance, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    contrast = table.early_minus_late.to_numpy()
    limit = float(np.quantile(np.abs(contrast), .98))
    color_options = dict(c=contrast, cmap='coolwarm', vmin=-limit, vmax=limit, s=3, alpha=.65, linewidths=0)
    anchors = landmarks(embedding, cfg.example_neighborhoods)
    neighbor_ids = NearestNeighbors(n_neighbors=cfg.example_neighbors).fit(embedding).kneighbors(embedding[anchors], return_distance=False)
    envelope = np.quantile(normalized[neighbor_ids], [.1,.9], axis=1)
    profile_limits = (float(envelope[0].min())-.25, float(envelope[1].max())+.25)
    fig = plt.figure(figsize=(12,6.5), layout='constrained')
    grid = fig.add_gridspec(2,4,width_ratios=[1.25,1.25,1,1])
    ax = fig.add_subplot(grid[:,:2])
    points = ax.scatter(*embedding.T, **color_options)
    map_axes(ax, f'Single-trial response shapes · {len(table):,} trials')
    fig.colorbar(points, ax=ax, shrink=.7, label='Early − late normalized response')
    examples = []
    # Eight profiles in the right half; letters identify map neighborhoods, not classes.
    inner = grid[:,2:].subgridspec(4,2)
    for i,(index,neighbors) in enumerate(zip(anchors,neighbor_ids)):
        letter = chr(65+i)
        ax.scatter(*embedding[index], s=150, color='white', edgecolor='.2', linewidth=.8, zorder=5)
        ax.text(*embedding[index],letter,ha='center',va='center',fontsize=9,zorder=6)
        profile = fig.add_subplot(inner[i//2,i%2])
        curves = normalized[neighbors]
        low, high = np.quantile(curves,[.1,.9],axis=0)
        profile.fill_between(times,low,high,color='#607e8b',alpha=.18)
        profile.plot(times,curves.mean(axis=0),color='#365d70',lw=1.5)
        profile.axvline(0,color='.5',ls=':',lw=.6)
        profile.axhline(0,color='.6',lw=.5)
        profile.set(title=letter,xlim=(times[0],times[-1]),xticks=[0,2,4],ylim=profile_limits)
        profile.grid(alpha=.12)
        if i//2 == 3:
            profile.set_xlabel('Time from go cue (s)')
        else:
            profile.tick_params(labelbottom=False)
        if i%2 == 0:
            profile.set_ylabel('Response')
        examples.append(dict(neighborhood=letter,anchor_cache_row=int(table.cache_row.iloc[index]),
            neuron_count=int(table.unit_index.iloc[neighbors].nunique()),
            largest_neuron_fraction=float(table.unit_index.iloc[neighbors].value_counts(normalize=True).max())))
    fig.savefig(output/'shape_atlas.png',dpi=200)
    plt.close(fig)
    pd.DataFrame(examples).to_csv(output/'example_neighborhoods.csv',index=False)
    pd.DataFrame([dict(neighborhood=chr(65+i),time_s=t,mean_response=v)
                  for i,neighbors in enumerate(neighbor_ids) for t,v in zip(times,normalized[neighbors].mean(axis=0))]).to_csv(output/'neighborhood_curves.csv',index=False)

    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    animal_colors=dict(zip(sorted(table.animal.unique()),['#715aa5','#3c9780','#bf8045','#4e8eb3']))
    panels=[('shape',{1:'#765a9e',2:'#3b8d80'},{1:'Dip / recovery',2:'Rise / decay'},'Broad shape families'),
            ('label',{'Unlabeled':'.8','D1':'#d17b31','D2':'#347eb8'},{'Unlabeled':'Untagged'},'Cell type'),
            ('ccf_acronym',{'CP':'#547e96','ACB':'#ae8d55'},{},'Brain region'),
            ('condition',{'Excluded':'.85','No response':'.65','Reward':'#368c72','Omission':'#885fa5'},{},'Trial outcome'),
            ('animal',animal_colors,{},'Animal')]
    rng=np.random.default_rng(cfg.seed)
    for ax,(field,colors,names,title) in zip(axes.ravel(),panels):
        # Interleave category points to avoid one dense group hiding another.
        order=rng.permutation(len(table))
        rgba=[colors.get(value,'.85') for value in table[field].to_numpy()[order]]
        ax.scatter(*embedding[order].T,c=rgba,s=3,alpha=.55,linewidths=0)
        for value,color in colors.items():
            if table[field].eq(value).any():
                ax.scatter([],[],s=18,color=color,label=names.get(value,str(value)))
        if field=='label':
            for value in ['D1','D2']:
                take=table.label.eq(value).to_numpy()
                ax.scatter(*embedding[take].T,color=colors[value],s=4,alpha=.65,linewidths=0)
        map_axes(ax,title)
        ax.legend(frameon=False,fontsize=8,markerscale=1,ncol=2,loc='upper right')
    ax=axes.ravel()[-1]
    ax.scatter(*embedding.T,s=3,color='.87',linewidths=0)
    means=pd.DataFrame(embedding,columns=['x','y']).assign(unit=table.unit_index.to_numpy()).groupby('unit').mean()
    chosen=[0]
    nearest=np.full(len(means),np.inf)
    for _ in range(3):
        nearest=np.minimum(nearest,((means.to_numpy()-means.iloc[chosen[-1]].to_numpy())**2).sum(axis=1))
        chosen.append(int(np.argmax(nearest)))
    for index,color in zip(chosen,['#715aa5','#3c9780','#bf8045','#4e8eb3']):
        unit=means.index[index]
        take=table.unit_index.eq(unit).to_numpy()
        ax.scatter(*embedding[take].T,color=color,s=20,label=f'Unit {unit}',edgecolor='white',linewidth=.3)
    map_axes(ax,'Example neurons: trials across the map')
    ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper right')
    fig.savefig(output/'biological_overlays.png',dpi=200)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(9,7),layout='constrained')
    for ax,(name,coordinates) in zip(axes.ravel(),[(f'UMAP · {cfg.neighbors} neighbors',embedding)]+alternatives+[('PCA',pca)]):
        ax.scatter(*coordinates.T,**color_options)
        map_axes(ax,name)
        if name=='PCA':
            ax.set(xlabel=f'PC1 ({100*variance[0]:.1f}%)',ylabel=f'PC2 ({100*variance[1]:.1f}%)')
    fig.savefig(output/'projection_checks.png',dpi=180)
    plt.close(fig)


def run(cfg):
    require_compute()
    from umap import UMAP
    source,output=resolve(cfg.source),resolve(cfg.output)
    output.mkdir(parents=True,exist_ok=True)
    saved_cfg=OmegaConf.load(source/'config.yaml')
    if OmegaConf.to_container(saved_cfg.unit_filters)!=load_unit_filters():
        raise ValueError('Cached shape analysis uses different unit filters')
    cached=np.load(resolve(cfg.cache))
    if str(cached['fingerprint'])!=saved_cfg.resolved.source_fingerprint:
        raise ValueError('Reconstruction cache does not match shape analysis')
    all_trials=pd.read_csv(source/'trial_shapes.csv')
    all_trials['cache_row']=np.arange(len(all_trials))
    units=pd.read_csv(source/'neuron_repertoires.csv')
    eligible=all_trials[(all_trials.split=='test')&(all_trials['shape']>0)]
    rng=np.random.default_rng(cfg.seed)
    rows=np.concatenate([rng.choice(g.index,min(cfg.trials_per_unit,len(g)),replace=False)
                         for _,g in eligible.groupby('unit_index')])
    table=all_trials.loc[rows].copy().reset_index(drop=True)
    rates=cached['rates'][table.cache_row.to_numpy()]
    times=cached['times']
    centered=rates-rates.mean(axis=1,keepdims=True)
    normalized=centered/np.maximum(np.sqrt((centered**2).mean(axis=1,keepdims=True)),1e-12)
    features=normalized/np.sqrt(len(times))
    table=table.merge(units[['unit_index','global_unit_id','animal','recording_file','label','ccf_acronym']],on='unit_index',validate='many_to_one')
    behavior=pd.read_csv(resolve(cfg.biology)/'behavior_trials.csv')
    table=table.merge(behavior[['recording_file','source_trial_row','condition']],on=['recording_file','source_trial_row'],validate='many_to_one',how='left')
    if table.condition.isna().any():
        raise ValueError('Missing behavioral annotation')
    table['early_minus_late']=normalized[:,(times>=0)&(times<1)].mean(axis=1)-normalized[:,(times>=2)&(times<5)].mean(axis=1)
    print(f'Embedding {len(table):,} trial shapes from {table.unit_index.nunique()} units; no biological labels used for fitting.',flush=True)
    options=dict(n_components=2,min_dist=cfg.min_dist,metric='euclidean',n_epochs=cfg.epochs,random_state=cfg.seed,n_jobs=1)
    embedding=UMAP(n_neighbors=cfg.neighbors,**options).fit_transform(features)
    table['umap_1'],table['umap_2']=embedding.T
    alternatives=[]
    for neighbors in cfg.sensitivity_neighbors:
        print(f'Projection check: {neighbors} neighbors.',flush=True)
        other=UMAP(n_neighbors=neighbors,**options).fit_transform(features)
        alternatives.append((f'UMAP · {neighbors} neighbors',other))
        table[f'umap_{neighbors}_1'],table[f'umap_{neighbors}_2']=other.T
    principal=PCA(n_components=2,random_state=cfg.seed)
    pca=principal.fit_transform(features)
    table['pc1'],table['pc2']=pca.T
    table.to_csv(output/'trial_coordinates.csv',index=False)
    cfg.unit_filters=saved_cfg.unit_filters
    cfg.resolved=dict(source_fingerprint=str(cached['fingerprint']),units=int(table.unit_index.nunique()),trials=len(table),
        selection='Up to 20 randomly selected assigned held-out trials per unit; zero-spike/flat trials unresolved and omitted',
        features='110-bin reconstructed response; subtract trial mean and divide by L2 norm; no time warping',
        fit='UMAP on complete normalized response curves, without labels, outcomes, or neuron IDs',
        profiles='100 nearest projected neighbors of each labeled map location; mean and 10th–90th percentile; letters are not clusters',
        pca_variance_fraction=principal.explained_variance_ratio_.tolist())
    OmegaConf.save(cfg,output/'config.yaml')
    draw(cfg,table,normalized,times,embedding,alternatives,pca,principal.explained_variance_ratio_,output)
    print(f'Saved {output}',flush=True)
