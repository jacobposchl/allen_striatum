"""Shared correlation readout across conditions, holding out entire neurons."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.trial_embedding_clusters import load_embeddings


def group_splits(groups, folds, seed):
    unique = np.unique(groups)
    for train, test in KFold(folds,shuffle=True,random_state=seed).split(unique):
        yield np.flatnonzero(np.isin(groups,unique[train])), np.flatnonzero(np.isin(groups,unique[test]))


def ridge_path(x, y, test, alphas, components=None, standardize=False):
    center=x.mean(0);scale=x.std(0) if standardize else np.ones(x.shape[1])
    scale=np.where(scale>1e-9,scale,1)
    a=(x-center)/scale; b=(test-center)/scale
    u,s,v=np.linalg.svd(a,full_matrices=False)
    if components is not None:
        u,s,v=u[:,:components],s[:components],v[:components]
    weights=(s[:,None]/(s[:,None]**2+alphas[None,:]))*(u.T@(y-y.mean()))[:,None]
    coefficients=v.T@weights/scale[:,None]
    intercepts=y.mean()-center@coefficients
    return test@coefficients+intercepts,coefficients,intercepts


def run(cfg):
    embedding_cfg=OmegaConf.load(cfg.embedding_config)
    source=Path(embedding_cfg.source)
    parent=Path(embedding_cfg.output)/'trial_level/embedding_clusters'
    points=pd.read_csv(parent/'point_assignments.csv')
    targets=pd.read_csv(cfg.correlations)
    vectors,counts,_=load_embeddings(source,points)
    joined=points.merge(targets[['condition','unit_id','correlation']],on=['condition','unit_id'],how='left',validate='many_to_one')
    pd.testing.assert_frame_equal(points,joined[points.columns])
    groups=list(joined[joined.correlation.notna()].groupby(['condition','unit_id'],sort=True))
    rows=pd.DataFrame([dict(condition=c,unit_id=u,correlation=g.correlation.iloc[0],points=len(g)) for (c,u),g in groups])
    x=np.stack([vectors[g.index].astype(float).mean(0) for _,g in groups])
    activity=np.array([[np.log1p(counts[g.index].sum(1)).mean(),(counts[g.index,0]==0).mean(),(counts[g.index,1]==0).mean()] for _,g in groups])
    labels=rows.condition.to_numpy();neurons=rows.unit_id.to_numpy();y=rows.correlation.to_numpy()
    onehot=np.column_stack([labels==c for c in CONDITIONS]).astype(float)
    output=Path(cfg.output)/'pooled';output.mkdir(parents=True,exist_ok=True)
    alphas=np.logspace(-5,3,33)
    folds=list(group_splits(neurons,cfg.folds,cfg.seed))
    predictions={};selections=[];saved={}
    specs=[(f'pc{n}',x,int(n),False) for n in cfg.components]
    specs += [('embedding_plus_condition',np.column_stack([x,onehot]),None,False),
              ('activity_plus_condition',np.column_stack([activity,onehot]),None,True)]
    with threadpool_limits(limits=cfg.cpu_threads):
        for name,features,k,scale in specs:
            predicted=np.full(len(y),np.nan)
            for fold,(train,test) in enumerate(folds):
                assert not set(neurons[train])&set(neurons[test])
                loss=np.zeros(len(alphas));total=0
                for a,b in group_splits(neurons[train],3,cfg.seed+fold):
                    inner_train,inner_test=train[a],train[b]
                    fitted,_,_=ridge_path(features[inner_train],y[inner_train],features[inner_test],alphas,k,scale)
                    loss+=((fitted-y[inner_test,None])**2).sum(0);total+=len(inner_test)
                chosen=int(np.argmin(loss/total))
                fitted,_,_=ridge_path(features[train],y[train],features[test],alphas[[chosen]],k,scale)
                predicted[test]=fitted[:,0]
                selections.append(dict(model=name,fold=fold,alpha=alphas[chosen]))
            predictions[name]=predicted
            print(f'{name}: pooled held-out R2={r2_score(y,predicted):.3f}; r={pearsonr(y,predicted).statistic:.3f}',flush=True)
        # Training-fold condition means cannot exploit held-out neuron identity.
        baseline=np.full(len(y),np.nan)
        for train,test in folds:
            means={c:y[train][labels[train]==c].mean() for c in CONDITIONS}
            baseline[test]=[means[c] for c in labels[test]]
        predictions['condition_only']=baseline
        # Fit the descriptive shared axis with a group-CV-selected penalty.
        loss=np.zeros(len(alphas))
        for train,test in folds:
            fitted,_,_=ridge_path(x[train],y[train],x[test],alphas,128)
            loss+=((fitted-y[test,None])**2).sum(0)
        chosen=int(np.argmin(loss))
        _,coef,intercept=ridge_path(x,y,x,alphas[[chosen]],128)
        saved=dict(coefficient=coef[:,0],intercept=intercept[0],alpha=alphas[chosen])
    metrics=[]
    for name,predicted in predictions.items():
        rows[name]=predicted
        for condition in ['pooled']+list(CONDITIONS):
            mask=np.ones(len(y),bool) if condition=='pooled' else labels==condition
            metrics.append(dict(model=name,condition=condition,rows=int(mask.sum()),neurons=len(np.unique(neurons[mask])),
                                r2=r2_score(y[mask],predicted[mask]),pearson=pearsonr(y[mask],predicted[mask]).statistic))
    table=pd.DataFrame(metrics)
    print(table[table.model.isin(['pc128','condition_only','embedding_plus_condition','activity_plus_condition'])].to_string(index=False))
    # Descriptive diagnostic: variation across conditions within each neuron.
    centered=rows.groupby('unit_id')[['correlation','pc128']].transform(lambda z:z-z.mean())
    eligible=rows.groupby('unit_id').unit_id.transform('size').gt(1)
    print(f'Within-neuron condition-change diagnostic: R2={r2_score(centered.loc[eligible,"correlation"],centered.loc[eligible,"pc128"]):.3f}, r={pearsonr(centered.loc[eligible,"correlation"],centered.loc[eligible,"pc128"]).statistic:.3f}')
    rows.to_csv(output/'heldout_neuron_predictions.csv',index=False)
    table.to_csv(output/'readout_metrics.csv',index=False)
    pd.DataFrame(selections).to_csv(output/'fold_regularization.csv',index=False)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/shared_direction.npz',**saved)
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    palette=plt.get_cmap('tab10')
    for i,c in enumerate(CONDITIONS):
        mask=labels==c
        axes[0].scatter(y[mask],predictions['pc128'][mask],s=12,alpha=.5,color=palette(i),label=c.replace('_',' · '))
    axes[0].plot([-1,1],[-1,1],ls='--',lw=1,color='gray')
    axes[0].set(xlabel='Observed correlation with neuron 598',ylabel='Shared-direction prediction · held-out neurons',title=f'One direction across all conditions\nR²={r2_score(y,predictions["pc128"]):.2f} · r={pearsonr(y,predictions["pc128"]).statistic:.2f}')
    axes[0].legend(fontsize=8,frameon=False)
    scores=[r2_score(y,predictions[f'pc{n}']) for n in cfg.components]
    axes[1].plot(list(cfg.components),scores,'o-',color='#306b99')
    axes[1].axhline(r2_score(y,baseline),ls=':',color='gray',label='Condition only')
    axes[1].axhline(r2_score(y,predictions['activity_plus_condition']),ls='--',color='#ba7028',label='Activity + condition')
    axes[1].set(xscale='log',xticks=list(cfg.components),xticklabels=list(cfg.components),xlabel='Number of pooled PCs',ylabel='Pooled held-out R²',title='Information across embedding dimensions')
    axes[1].legend(fontsize=8,frameon=False)
    names=['condition_only','activity_plus_condition','pc128','embedding_plus_condition']
    axes[2].bar(np.arange(4),[r2_score(y,predictions[n]) for n in names],color=['#999999','#ba7028','#306b99','#679cba'])
    axes[2].set(xticks=np.arange(4),xticklabels=['Condition\nonly','Activity +\ncondition','Shared\ndirection','Shared direction\n+ condition'],ylabel='Pooled held-out R²',title='Shared direction versus baselines')
    fig.suptitle(f'Pooled neuron 598 correlation readout · {len(rows)} neuron–condition observations / {len(np.unique(neurons))} neurons',fontsize=15)
    fig.tight_layout(rect=(0,.12,1,.91))
    fig.text(.05,.025,'Target: −1 to +3 s bout-onset PSTH correlation. Each observation averages its neuron’s embeddings within one condition.\n'
             'All conditions from each neuron stay together in outer and inner folds. PCA and regularization fit on training neurons only.\n'
             'Shared direction has no condition labels; adding condition supplies intercept shifts, not separate embedding slopes.',fontsize=9)
    fig.savefig(output/'pooled_correlation_readout.png',dpi=180);plt.close(fig)
