"""Unique-neuron composition of local neighborhoods in the existing shape UMAP."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.neighbors import NearestNeighbors
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.dunl_shape_umap import map_axes


def run(cfg):
    require_compute()
    source, output = resolve(cfg.source), resolve(cfg.output)
    saved_cfg = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(saved_cfg.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Saved UMAP uses different unit filters')
    table = pd.read_csv(source/'trial_coordinates.csv')
    coordinates = table[['umap_1','umap_2']].to_numpy()
    if not np.isfinite(coordinates).all() or not 1 <= cfg.neighborhood_trials <= len(table):
        raise ValueError('Invalid coordinates or neighborhood size')
    for field in ['label','ccf_acronym']:
        if table.groupby('unit_index')[field].nunique().max() != 1:
            raise ValueError(f'{field} is inconsistent across trials of a neuron')
    units = table.drop_duplicates('unit_index').set_index('unit_index')
    neighbors = NearestNeighbors(n_neighbors=cfg.neighborhood_trials).fit(coordinates).kneighbors(
        coordinates, return_distance=False)
    ids = table.unit_index.to_numpy()
    counts = np.empty((len(table),3),dtype=int)
    region_counts = np.empty((len(table),2),dtype=int)
    groups = [('CP','D1'),('CP','D2'),('ACB','D1'),('ACB','D2')]
    joint_counts = np.empty((len(table),len(groups)),dtype=int)
    group_sizes = np.array([(units.ccf_acronym.eq(region)&units.label.eq(label)).sum() for region,label in groups])
    if np.any(group_sizes == 0):
        raise ValueError('Each requested region/cell-type group must contain neurons')
    for row, near in enumerate(neighbors):
        unique = np.unique(ids[near])
        labels = units.loc[unique,'label']
        counts[row] = len(unique), labels.eq('D1').sum(), labels.eq('D2').sum()
        regions = units.loc[unique,'ccf_acronym']
        region_counts[row] = regions.eq('CP').sum(), regions.eq('ACB').sum()
        joint_counts[row] = [(regions.eq(region)&labels.eq(label)).sum() for region,label in groups]
    fractions = counts[:,1:] / counts[:,:1]
    assert np.all(fractions.sum(axis=1) <= 1)
    tagged_count = counts[:,1:].sum(axis=1)
    d1_share = np.divide(counts[:,1], tagged_count, out=np.full(len(table),np.nan), where=tagged_count>0)
    if not np.array_equal(region_counts.sum(axis=1), counts[:,0]):
        raise ValueError('Expected only CP and ACB neurons in the shared-filter cohort')
    cp_share = region_counts[:,0]/region_counts.sum(axis=1)
    cp_baseline = float(units.ccf_acronym.eq('CP').mean())
    cp_excess_pp = 100*(cp_share-cp_baseline)
    np.testing.assert_array_equal(joint_counts.sum(axis=1),tagged_count)
    joint_fractions = joint_counts/counts[:,:1]
    joint_enrichment = joint_fractions/(group_sizes/len(units))
    regional_d1_balance = np.full((len(table),2),np.nan)
    for region_index in range(2):
        pair = joint_enrichment[:,2*region_index:2*region_index+2]
        total = pair.sum(axis=1)
        regional_d1_balance[:,region_index] = np.divide(pair[:,0],total,
            out=np.full(len(table),np.nan),where=total>0)
    output.mkdir(parents=True,exist_ok=True)
    result = table[['cache_row','unit_index','umap_1','umap_2']].copy()
    result[['local_neurons','local_d1_neurons','local_d2_neurons']] = counts
    result[['d1_fraction','d2_fraction']] = fractions
    result['d1_fraction_among_tagged'] = d1_share
    result[['local_cp_neurons','local_acb_neurons']] = region_counts
    result['cp_fraction'] = cp_share
    result['cp_excess_percentage_points'] = cp_excess_pp
    for index,(region,label) in enumerate(groups):
        prefix = f'{region.lower()}_{label.lower()}'
        result[f'local_{prefix}_neurons'] = joint_counts[:,index]
        result[f'{prefix}_fraction'] = joint_fractions[:,index]
        result[f'{prefix}_fold_enrichment'] = joint_enrichment[:,index]
    for index,region in enumerate(['CP','ACB']):
        result[f'{region.lower()}_normalized_d1_balance'] = regional_d1_balance[:,index]
    result.to_csv(output/'local_neuron_fractions.csv',index=False)
    cfg.resolved = dict(source_fingerprint=saved_cfg.resolved.source_fingerprint,
        coordinates='Original saved UMAP coordinates; no refitting or resampling',
        neighborhood='100 closest trial dots in the displayed 2D UMAP, including the query dot'.replace('100',str(cfg.neighborhood_trials)),
        numerator='Distinct D1 neurons in the neighborhood',
        denominator='Distinct D1 plus D2 neurons in the neighborhood; untagged excluded; each neuron counted once',
        color_scale='Blue: 0% D1 (100% D2); neutral: 50% D1; orange: 100% D1; neighborhoods without tagged neurons gray',
        units=len(units),trials=len(table),minimum_local_neurons=int(counts[:,0].min()),
        median_local_neurons=float(np.median(counts[:,0])),maximum_local_neurons=int(counts[:,0].max()),
        overall_d1_fraction=float(units.label.eq('D1').mean()),overall_d2_fraction=float(units.label.eq('D2').mean()),
        region_composition='Distinct CP / (CP + ACB) neurons; includes tagged and untagged; each neuron counted once',
        region_color_scale='Local CP fraction minus overall unique-neuron CP fraction, in percentage points; zero neutral; blue ACB-enriched; orange CP-enriched; each side scaled to its observed extreme',
        region_color_limits_pp=[float(cp_excess_pp.min()),float(cp_excess_pp.max())],
        overall_cp_fraction=cp_baseline,
        region_cell_type_composition='For each of CP-D1, CP-D2, ACB-D1 and ACB-D2: local fraction of all unique neurons divided by the group fraction of all cohort neurons; 1x equals overall prevalence',
        region_cell_type_group_sizes={f'{region}-{label}':int(size) for (region,label),size in zip(groups,group_sizes)},
        region_cell_type_color_scale='D1 orange; D2 blue; same fold-enrichment scale in all panels; saturation at configured maximum',
        within_region_balance='(local D1 count / region total D1 count) divided by the sum of corresponding D1 and D2 normalized counts; 0 D2 only, 0.5 regional population mix, 1 D1 only; neighborhoods without either tagged type gray')
    OmegaConf.save(cfg,output/'config.yaml')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
    plt.rcParams.update({'font.size':11})
    cmap = LinearSegmentedColormap.from_list('blue_to_orange',['#347eb8','#f0f0f0','#d17b31'])
    cmap.set_bad('#aaaaaa')
    for values,positive,negative,filename in [
        (d1_share,'D1','D2','d1_d2_neuron_fractions.png'),
        (cp_excess_pp,'CP','ACB','cp_acb_neuron_fractions.png')]:
        fig, ax = plt.subplots(figsize=(7.2,5.8),layout='constrained')
        norm = (TwoSlopeNorm(vmin=min(float(values.min()),-1e-6),vcenter=0,vmax=max(float(values.max()),1e-6))
                if positive=='CP' else Normalize(vmin=0,vmax=1))
        scatter = ax.scatter(*coordinates.T,c=values,cmap=cmap,norm=norm,
            s=5,linewidths=0,alpha=1,plotnonfinite=True)
        map_axes(ax,'CP / ACB · relative enrichment' if positive=='CP' else f'Local {positive} / {negative} composition')
        ax.set_aspect('equal',adjustable='box')
        if positive=='CP':
            bar = fig.colorbar(scatter,ax=ax,shrink=.85,pad=.02,label=f'CP fraction − {100*cp_baseline:.1f}% baseline (pp)')
            ticks = [float(values.min()),float(values.min())/2,0,float(values.max())/2,float(values.max())]
            bar.set_ticks(ticks,labels=[f'{ticks[0]:+.1f} · ACB',f'{ticks[1]:+.1f}','0',f'{ticks[3]:+.1f}',f'{ticks[4]:+.1f} · CP'])
        else:
            bar = fig.colorbar(scatter,ax=ax,shrink=.85,pad=.02,label=f'{positive} / ({positive} + {negative})')
            bar.set_ticks([0,.25,.5,.75,1],labels=[f'100% {negative}',f'25% {positive}','50 / 50',f'75% {positive}',f'100% {positive}'])
        fig.savefig(output/filename,dpi=200)
        plt.close(fig)
        print(f'Saved {output}/{filename}',flush=True)
    fig,axes = plt.subplots(2,2,figsize=(10,8.2),layout='constrained',sharex=True,sharey=True)
    limit = float(cfg.get('region_cell_type_max_enrichment',3.0))
    for index,(ax,(region,label)) in enumerate(zip(axes.flat,groups)):
        color = '#d17b31' if label=='D1' else '#347eb8'
        group_cmap = LinearSegmentedColormap.from_list(label,['#f4f4f4',color])
        points = ax.scatter(*coordinates.T,c=joint_enrichment[:,index],cmap=group_cmap,
            vmin=0,vmax=limit,s=4,linewidths=0)
        map_axes(ax,f'{region}–{label} · {group_sizes[index]} neurons')
        ax.set_aspect('equal',adjustable='box')
        bar = fig.colorbar(points,ax=ax,shrink=.8,pad=.02,
            extend='max' if joint_enrichment[:,index].max()>limit else 'neither',
            label='Local fraction / overall fraction')
        ticks = sorted(set([0.,1.,limit/2,limit]))
        bar.set_ticks(ticks,labels=[f'{v:g}×' for v in ticks])
    fig.savefig(output/'region_cell_type_enrichment.png',dpi=200)
    plt.close(fig)
    print(f'Saved {output}/region_cell_type_enrichment.png',flush=True)
    fig,axes = plt.subplots(1,2,figsize=(12,5.2),layout='constrained',sharex=True,sharey=True)
    for index,(ax,region) in enumerate(zip(axes,['CP','ACB'])):
        points = ax.scatter(*coordinates.T,c=regional_d1_balance[:,index],cmap=cmap,
            vmin=0,vmax=1,s=5,linewidths=0,plotnonfinite=True)
        n_d1,n_d2 = group_sizes[2*index:2*index+2]
        map_axes(ax,f'{region} · {n_d1} D1 / {n_d2} D2 neurons')
        ax.set_aspect('equal',adjustable='box')
    bar = fig.colorbar(points,ax=axes,shrink=.85,pad=.02,label='Relative D1 / D2 balance')
    bar.set_ticks([0,.25,.5,.75,1],labels=['D2 only','D2-enriched','Regional mix','D1-enriched','D1 only'])
    fig.savefig(output/'within_region_d1_d2_balance.png',dpi=200)
    plt.close(fig)
    print(f'Saved {output}/within_region_d1_d2_balance.png',flush=True)
    print('Group sizes:',dict(zip([f'{r}-{l}' for r,l in groups],group_sizes.tolist())),flush=True)
    print(f'{len(table):,} dots; {len(units)} neurons; local unique-neuron count '
          f'{counts[:,0].min()}–{counts[:,0].max()}, median {np.median(counts[:,0]):.0f}.',flush=True)
    print(f'D1 fraction range {fractions[:,0].min():.3f}–{fractions[:,0].max():.3f}; '
          f'D2 {fractions[:,1].min():.3f}–{fractions[:,1].max():.3f}.',flush=True)
