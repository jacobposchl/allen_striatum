"""Refit independent CP and ACB UMAPs directly from final neuron identities."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from umap import UMAP

from src.experiments.reconstruction.shared_latent_maps import plot_metadata


def run(source):
    source=Path(source);cfg=OmegaConf.load(source/'config.yaml')
    output=source/'neuron_region_umaps';output.mkdir(exist_ok=True)
    arrays,tables=[],[]
    keys=['session','unit_id','source_unit_row']
    for item in pd.read_csv(source/'recordings.csv').itertuples():
        units=pd.read_csv(source/'recordings'/item.session/'units.csv')
        with np.load(source/'epochs'/f'epoch_{cfg.epochs:02d}'/f'{item.session}_embeddings.npz') as z:
            values=z['static_embeddings'].copy()
        if len(values)!=len(units): raise ValueError('Neuron identity ordering mismatch')
        arrays.append(values)
        tables.append(pd.DataFrame(dict(session=item.session,unit_id=units.id,source_unit_row=units.source_unit_row,
                                         expected_region=units.ccf_acronym)))
    values=np.concatenate(arrays)
    metadata=pd.read_csv(source/'joint_neuron_latent_maps/neuron_umap_coordinates.csv').drop(columns=['umap_1','umap_2'])
    frame=pd.concat(tables,ignore_index=True).merge(metadata,on=keys,validate='one_to_one',how='left',sort=False)
    if frame.isna().any().any() or not frame.region.equals(frame.expected_region):
        raise ValueError('Regional metadata mismatch')
    frame=frame.drop(columns='expected_region')
    if not np.isfinite(values).all() or set(frame.region)!={'CP','ACB'}:
        raise ValueError('Expected finite CP and ACB neuron latents')
    settings=dict(n_components=2,n_neighbors=30,min_dist=.15,metric='cosine',n_epochs=300,random_state=17,n_jobs=1)
    OmegaConf.save(OmegaConf.create(dict(source=str(source),epoch=int(cfg.epochs),
        input='Original 128D final neuron identities; filter by region before each independent fit.',
        umap=settings)),output/'config.yaml')
    global_palettes={
        'animal':dict(zip(sorted(frame.animal.unique()),['#365C99','#B36332','#82559C','#27877E'])),
        'session':dict(zip(sorted(frame.session.unique()),plt.get_cmap('tab20').colors)),
    }
    maximum=float(frame.firing_rate_hz.max())
    summary=[]
    for region in ['CP','ACB']:
        mask=frame.region.eq(region).to_numpy()
        selected=frame.loc[mask].copy()
        print(f'Fitting {region}: {mask.sum()} neurons × {values.shape[1]} latent dimensions.',flush=True)
        reducer=UMAP(**settings)
        xy=reducer.fit_transform(values[mask])
        if xy.shape!=(int(mask.sum()),2) or not np.isfinite(xy).all():
            raise ValueError('Invalid regional UMAP')
        if reducer.graph_.shape!=(int(mask.sum()),int(mask.sum())):
            raise ValueError('The regional fit contains the wrong neuron count')
        selected['umap_1'],selected['umap_2']=xy.T
        selected.to_csv(output/f'{region.lower()}_umap_coordinates.csv',index=False)
        palettes={field:{label:color for label,color in palette.items() if label in set(selected[field])}
                  for field,palette in global_palettes.items()}
        note=(f'UMAP refit using only {region} neurons, directly from original 128D session-averaged neuron latents. No PCA preprocessing.\n'
              'Cosine distance; 30 neighbors; min_dist 0.15; 300 epochs; seed 17. Shared metadata colors and logarithmic firing-rate scale.\n'
              'CP and ACB fits are independent: their coordinate positions, orientations, and distances are not directly comparable.')
        plot_metadata(selected,output/f'{region.lower()}_umap.png',
            f'{region} neuron latents · independently refit UMAP · epoch {cfg.epochs}',note,
            'Full-session mean firing rate',17,rate_max=maximum,palette_overrides=palettes)
        summary.append(dict(region=region,neurons=len(selected),sessions=selected.session.nunique(),
                            d1=int(selected.cell_type.eq('D1').sum()),d2=int(selected.cell_type.eq('D2').sum()),
                            untagged=int(selected.cell_type.eq('Untagged').sum())))
    pd.DataFrame(summary).to_csv(output/'region_counts.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print(f'Completed: {output}',flush=True)
