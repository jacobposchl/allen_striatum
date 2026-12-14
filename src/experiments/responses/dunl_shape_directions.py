"""Cross-validated within-neuron axes in fixed projections and original response space."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve,require_compute
from src.data.unit_filters import load_unit_filters


def covariances(points, masks):
    counts=masks.sum(axis=1)
    means=(points*masks[...,None]).sum(axis=1)/counts[:,None]
    centered=(points-means[:,None])*masks[...,None]
    covariance=np.einsum('uti,utj->uij',centered,centered)/(counts-1)[:,None,None]
    return covariance,means


def normalized_covariance(covariance):
    trace=np.trace(covariance,axis1=1,axis2=2)
    if np.any(trace<=1e-12):
        raise ValueError('A neuron has no variation in a trial subset')
    return covariance/trace[:,None,None]


def principal_axes(covariance):
    return np.linalg.eigh(covariance)[1][:,:,-1]


def axis_capture(covariance, axes):
    return np.einsum('ui,uij,uj->u',axes,normalized_covariance(covariance),axes)


def fit_shared_axes(covariance,k,rng,starts=6):
    """Fit a union of axial directions; each neuron uses one direction through its mean."""
    covariance=normalized_covariance(covariance)
    individual=principal_axes(covariance)
    best=None
    for start in range(starts):
        if start==0:
            angles=np.linspace(0,np.pi,k,endpoint=False)
            axes=np.column_stack([np.cos(angles),np.sin(angles)])
        else:
            axes=individual[rng.choice(len(individual),k,replace=False)].copy()
        old=None
        for _ in range(50):
            score=np.einsum('ki,uij,kj->uk',axes,covariance,axes)
            labels=score.argmax(axis=1)
            if old is not None and np.array_equal(labels,old):
                break
            old=labels.copy()
            for j in range(k):
                if np.any(labels==j):
                    axes[j]=np.linalg.eigh(covariance[labels==j].mean(axis=0))[1][:,-1]
                else:
                    axes[j]=individual[rng.integers(len(individual))]
        score=np.einsum('ki,uij,kj->uk',axes,covariance,axes)
        total=score.max(axis=1).mean()
        if best is None or total>best[0]:
            best=(total,axes.copy(),score.argmax(axis=1))
    return best[1],best[2]


def split_masks(valid,rng):
    train=np.zeros_like(valid)
    for i,row in enumerate(valid):
        indices=np.flatnonzero(row)
        train[i,rng.choice(indices,len(indices)//2,replace=False)]=True
    return train,valid&~train


def pack(table,columns,units):
    counts=table.groupby('unit_index').size().reindex(units).to_numpy()
    points=np.zeros((len(units),counts.max(),len(columns)))
    valid=np.zeros(points.shape[:2],bool)
    for i,unit in enumerate(units):
        values=table.loc[table.unit_index==unit,columns].to_numpy()
        points[i,:len(values)]=values
        valid[i,:len(values)]=True
    return points,valid


def run(cfg):
    require_compute()
    rng=np.random.default_rng(cfg.seed)
    source,output=resolve(cfg.source),resolve(cfg.output)
    output.mkdir(parents=True,exist_ok=True)
    source_cfg=OmegaConf.load(source/'config.yaml')
    if OmegaConf.to_container(source_cfg.unit_filters)!=load_unit_filters():
        raise ValueError('Projection uses a different unit cohort')
    table=pd.read_csv(source/'trial_coordinates.csv')
    unit_ids=np.sort(table.unit_index.unique())
    units=table.drop_duplicates('unit_index').set_index('unit_index').loc[unit_ids,
        ['global_unit_id','recording_file','animal','label','ccf_acronym']].reset_index()
    spaces={'UMAP 30':['umap_1','umap_2'],'UMAP 15':['umap_15_1','umap_15_2'],
            'UMAP 100':['umap_100_1','umap_100_2'],'PCA 2D':['pc1','pc2']}
    original=np.load(resolve(cfg.cache))
    if str(original['fingerprint'])!=source_cfg.resolved.source_fingerprint:
        raise ValueError('Response cache does not match the embedding')
    raw=original['rates'][table.cache_row.to_numpy()]
    raw-=raw.mean(axis=1,keepdims=True)
    raw/=np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-12)
    features=np.zeros((len(units),20,raw.shape[1]))
    for i,unit in enumerate(unit_ids):
        rows=np.flatnonzero(table.unit_index.to_numpy()==unit)
        features[i,:len(rows)]=raw[rows]
    points,valid=pack(table,spaces['UMAP 30'],unit_ids)
    if features.shape[:2]!=valid.shape:
        raise ValueError('Unexpected number of sampled trials per neuron')
    split_assignments=[split_masks(valid,rng) for _ in range(cfg.splits)]
    comparison_rows,cv_rows=[],[]
    captures=[]
    for name,columns in spaces.items():
        coordinates,_=pack(table,columns,unit_ids)
        own=[]
        for split,(train,test) in enumerate(split_assignments):
            train_cov,_=covariances(coordinates,train)
            test_cov,_=covariances(coordinates,test)
            score=axis_capture(test_cov,principal_axes(train_cov))
            own.append(score)
            common=principal_axes(normalized_covariance(train_cov).mean(axis=0)[None])[0]
            shared=axis_capture(test_cov,np.tile(common,(len(units),1)))
            comparison_rows.append(dict(space=name,split=split,individual_axis_capture=score.mean(),
                                         one_shared_axis_capture=shared.mean()))
            if name=='UMAP 30':
                for k in cfg.axis_counts:
                    axes,labels=fit_shared_axes(train_cov,k,rng)
                    cv_rows.append(dict(split=split,axes=k,captured_fraction=axis_capture(test_cov,axes[labels]).mean()))
        own=np.asarray(own)
        print(f'{name}: own-axis held-out capture {100*own.mean():.1f}%',flush=True)
        if name=='UMAP 30':
            captures=own
    pd.DataFrame(comparison_rows).to_csv(output/'projection_comparison.csv',index=False)
    cv=pd.DataFrame(cv_rows)
    cv.to_csv(output/'shared_axes_validation.csv',index=False)
    cv_means=cv.groupby('axes').captured_fraction.mean()
    selected=int(cv_means[cv_means>=cv_means.max()-cfg.axis_tolerance].index.min())
    full_cov,centers=covariances(points,valid)
    own_axes=principal_axes(full_cov)
    eigenvalues=np.linalg.eigvalsh(full_cov)
    axes,membership=fit_shared_axes(full_cov,selected,rng,starts=20)
    angles=np.mod(np.arctan2(axes[:,1],axes[:,0]),np.pi)
    order=np.argsort(angles)
    remap=np.argsort(order)
    membership=remap[membership]
    axes,angles=axes[order],angles[order]
    radial=centers-centers.mean(axis=0)
    radial/=np.maximum(np.linalg.norm(radial,axis=1,keepdims=True),1e-12)
    radial_alignment=(own_axes*radial).sum(axis=1)**2
    radial_null=np.array([np.mean((own_axes[rng.permutation(len(units))]*radial).sum(axis=1)**2) for _ in range(1000)])
    units['x'],units['y']=centers.T
    units['axis_x'],units['axis_y']=own_axes.T
    units['axis_angle_deg']=np.degrees(np.mod(np.arctan2(own_axes[:,1],own_axes[:,0]),np.pi))
    units['axis_sd']=np.sqrt(eigenvalues[:,-1])
    units['full_axis_capture']=eigenvalues[:,-1]/eigenvalues.sum(axis=1)
    units['heldout_axis_capture']=np.mean(captures,axis=0)
    units['shared_axis']=membership+1
    units['radial_alignment_squared']=radial_alignment
    units.to_csv(output/'neuron_axes.csv',index=False)
    pd.DataFrame(dict(axis=np.arange(selected)+1,angle_deg=np.degrees(angles),
                      units=np.bincount(membership,minlength=selected))).to_csv(output/'shared_axes.csv',index=False)

    # Randomly regroup trials within recording, keeping unit sample sizes and recording geometry.
    null_scores=[]
    null_unit_scores=[]
    recording_groups=[np.flatnonzero(units.recording_file.to_numpy()==r) for r in units.recording_file.unique()]
    for rep in range(cfg.null_repeats):
        shuffled=points.copy()
        for rows in recording_groups:
            values=points[rows][valid[rows]]
            values=values[rng.permutation(len(values))]
            subset=shuffled[rows].copy()
            subset[valid[rows]]=values
            shuffled[rows]=subset
        own_folds,shared_folds=[],[]
        for train,test in split_assignments:
            a,_=covariances(shuffled,train); b,_=covariances(shuffled,test)
            own_folds.append(axis_capture(b,principal_axes(a)))
            shared_axes,labels=fit_shared_axes(a,selected,rng,starts=1)
            shared_folds.append(axis_capture(b,shared_axes[labels]).mean())
        own=np.mean(own_folds,axis=0)
        null_unit_scores.append(own)
        null_scores.append(dict(repeat=rep,individual_axis_capture=own.mean(),
                                units_above_75pct=int(np.sum(own>.75)),
                                selected_shared_axes_capture=np.mean(shared_folds)))
    null_scores=pd.DataFrame(null_scores)
    null_scores.to_csv(output/'shuffled_identity_controls.csv',index=False)
    units['shuffled_identity_capture']=np.mean(null_unit_scores,axis=0)
    units.to_csv(output/'neuron_axes.csv',index=False)
    print('Evaluating shared directions in the original 110-bin response space.',flush=True)
    mode_rows=[]
    for split,(train,test) in enumerate(split_assignments):
        a,_=covariances(features,train); b,_=covariances(features,test)
        _,vectors=np.linalg.eigh(normalized_covariance(a).mean(axis=0))
        vectors=vectors[:,::-1]
        b=normalized_covariance(b)
        energy=np.einsum('ik,uij,jk->uk',vectors,b,vectors)
        cumulative=energy.cumsum(axis=1).mean(axis=0)
        for k in cfg.original_mode_counts:
            mode_rows.append(dict(split=split,modes=k,captured_fraction=cumulative[k-1]))
    mode_results=pd.DataFrame(mode_rows)
    mode_results.to_csv(output/'original_space_validation.csv',index=False)
    feature_cov,_=covariances(features,valid)
    eigenvalues,vectors=np.linalg.eigh(normalized_covariance(feature_cov).mean(axis=0))
    vectors=vectors[:,::-1]
    pd.DataFrame(vectors[:,:6],index=original['times'],columns=[f'mode_{i+1}' for i in range(6)]).rename_axis('time_s').to_csv(output/'response_variation_modes.csv')
    cfg.unit_filters=source_cfg.unit_filters
    cfg.resolved=dict(units=len(units),trials=len(table),selected_axes=selected,
        validation='20 half-trial splits within neuron; directions and neuron-axis assignments fit on one half and scored on the other; fixed embeddings already include both halves',
        score='Projection variance divided by total within-neuron variance; equal neuron weighting',
        selection='Smallest shared-axis count within 1 percentage point of the best held-out capture among tested counts',
        null='Neuron identities shuffled within recording, preserving unit sample sizes and the recording point cloud',
        individual_axis_capture=float(np.mean(captures)),
        shuffled_identity_axis_capture=float(null_scores.individual_axis_capture.mean()),
        selected_shared_axis_capture=float(cv_means.loc[selected]),
        units_above_75pct=int(np.sum(units.heldout_axis_capture>.75)),
        shuffled_units_above_75pct=float(null_scores.units_above_75pct.mean()),
        radial_alignment=float(radial_alignment.mean()),radial_shuffled_orientation_alignment=float(radial_null.mean()),
        original_space_capture={str(k):float(v) for k,v in mode_results.groupby('modes').captured_fraction.mean().items()})
    OmegaConf.save(cfg,output/'config.yaml')
    print(OmegaConf.to_yaml(cfg.resolved),flush=True)
    from src.experiments.responses.dunl_shape_directions_plot import draw
    draw(cfg,table,units,points,valid,axes,cv,null_scores,mode_results,vectors,original['times'],output)
