"""Linear readout of neuron-level correlation, with whole neurons held out."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.trial_embedding_clusters import load_embeddings


def run(cfg):
    embedding_cfg = OmegaConf.load(cfg.embedding_config)
    parent = Path(embedding_cfg.output)/'trial_level/embedding_clusters'
    frame = pd.read_csv(parent/'point_assignments.csv')
    target = pd.read_csv(cfg.correlations)
    vectors, counts, _ = load_embeddings(Path(embedding_cfg.source),frame)
    vectors = vectors.astype(np.float64)
    joined = frame.merge(target[['condition','unit_id','correlation']],on=['condition','unit_id'],how='left',validate='many_to_one')
    pd.testing.assert_frame_equal(frame,joined[frame.columns])
    output = Path(cfg.output); output.mkdir(parents=True,exist_ok=True)
    alphas = np.logspace(-5,3,33)
    metrics=[];predictions=[];directions={};projections=[]
    fig,axes=plt.subplots(2,4,figsize=(17,9))
    with threadpool_limits(limits=cfg.cpu_threads):
        for c,condition in enumerate(CONDITIONS):
            subset = joined[joined.condition.eq(condition)&joined.correlation.notna()]
            groups = list(subset.groupby('unit_id',sort=True))
            ids = np.array([u for u,g in groups])
            x = np.stack([vectors[g.index].mean(0) for u,g in groups])
            y = np.array([g.correlation.iloc[0] for u,g in groups])
            # Simple activity covariates measured over exactly the same embedding points.
            activity = np.array([[np.log1p(counts[g.index].sum(1)).mean(),
                                  (counts[g.index,0]==0).mean(),
                                  (counts[g.index,1]==0).mean()] for u,g in groups])
            folds=list(KFold(n_splits=cfg.folds,shuffle=True,random_state=cfg.seed).split(x))
            baseline=np.zeros(len(y));preds={}
            for train,test in folds:
                baseline[test]=y[train].mean()
                assert not set(ids[train])&set(ids[test])
            for n in cfg.components:
                predicted=np.zeros(len(y))
                for train,test in folds:
                    model=make_pipeline(PCA(n_components=int(n),svd_solver='full'),RidgeCV(alphas=alphas))
                    model.fit(x[train],y[train]);predicted[test]=model.predict(x[test])
                preds[n]=predicted
                metrics.append(dict(condition=condition,model='embedding',components=n,neurons=len(y),
                                    heldout_r2=r2_score(y,predicted),heldout_pearson=pearsonr(y,predicted).statistic,
                                    training_mean_baseline_r2=r2_score(y,baseline)))
            activity_prediction=np.zeros(len(y))
            for train,test in folds:
                model=make_pipeline(StandardScaler(),RidgeCV(alphas=alphas))
                model.fit(activity[train],y[train]);activity_prediction[test]=model.predict(activity[test])
            metrics.append(dict(condition=condition,model='activity_only',components=3,neurons=len(y),
                                heldout_r2=r2_score(y,activity_prediction),heldout_pearson=pearsonr(y,activity_prediction).statistic,
                                training_mean_baseline_r2=r2_score(y,baseline)))
            model=RidgeCV(alphas=alphas).fit(x,y)
            full_prediction=model.predict(x)
            coef=model.coef_;directions[condition+'_coef']=coef
            directions[condition+'_unit_direction']=coef/np.linalg.norm(coef)
            directions[condition+'_intercept']=np.array(model.intercept_)
            full_r2=r2_score(y,full_prediction)
            for j,u in enumerate(ids):
                predictions.append(dict(condition=condition,unit_id=u,correlation=y[j],
                                        heldout_prediction=preds[128][j],fitted_prediction=full_prediction[j],
                                        activity_prediction=activity_prediction[j]))
            all_points=frame[frame.condition.eq(condition)].copy()
            all_points['direction_score']=vectors[all_points.index]@coef+model.intercept_
            projections.append(all_points)
            ax=axes[0,c]
            ax.scatter(y,preds[128],s=15,alpha=.65)
            ax.plot([-1,1],[-1,1],color='#888888',ls='--',lw=1)
            ax.set(xlim=(-1,1),ylim=(-1,1),xlabel='Observed PSTH correlation r',ylabel='Predicted r · held-out neurons',
                   title=f'{condition.replace("_"," · ").upper()}\n{len(y)} neurons · held-out R²={r2_score(y,preds[128]):.2f}')
            ax=axes[1,c]
            scores=[r2_score(y,preds[n]) for n in cfg.components]
            ax.plot(list(cfg.components),scores,'o-',color='#306b99',label='Embedding PCs → ridge')
            ax.axhline(r2_score(y,activity_prediction),color='#b66a2d',ls='--',label='Spike-count / phase covariates')
            ax.axhline(0,color='#888888',lw=.7)
            ax.set(xscale='log',xticks=list(cfg.components),xticklabels=list(cfg.components),
                   xlabel='Number of PCs available to readout',ylabel='Held-out R²',ylim=(min(-.15,min(scores)-.05),1))
            ax.tick_params(axis='x',labelsize=8)
            if c==0: ax.legend(fontsize=8,frameon=False)
            print(f'{condition}: N={len(y)}, full-fit R2={full_r2:.3f}; held-out 128D R2={r2_score(y,preds[128]):.3f}, Pearson={pearsonr(y,preds[128]).statistic:.3f}; activity-only R2={r2_score(y,activity_prediction):.3f}',flush=True)
            metrics.append(dict(condition=condition,model='embedding_full_fit_descriptive',components=128,neurons=len(y),
                                fitted_r2=full_r2,alpha=model.alpha_))
    fig.suptitle('Can a linear embedding direction predict correlation with MOp6b neuron 598?',fontsize=17)
    fig.tight_layout(rect=(0,.09,1,.94))
    fig.text(.06,.025,'Target: −1 to +3 s bout-onset PSTH correlation. One sample per neuron and condition; embedding vectors averaged over its UMAP trials.\n'
             'Five-fold held-out-neuron evaluation; PCA fitted inside each training fold; ridge penalty selected by training-only leave-one-out CV.\n'
             'This tests a linear readout of condition-averaged neuron embeddings, not moment-to-moment coupling or direct connectivity.',fontsize=10)
    fig.savefig(output/'correlation_direction_readout.png',dpi=180);plt.close(fig)
    pd.DataFrame(metrics).to_csv(output/'readout_metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(output/'neuron_predictions.csv',index=False)
    pd.concat(projections).to_csv(output/'point_direction_scores.csv',index=False)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/linear_directions.npz',**directions)
    OmegaConf.save(cfg,output/'config.yaml')
    # Display the all-neuron fitted direction on unchanged UMAP coordinates.
    projected=pd.concat(projections)
    fig,axes=plt.subplots(2,2,figsize=(12,10))
    rng=np.random.default_rng(cfg.seed)
    for condition,ax in zip(CONDITIONS,axes.ravel()):
        part=projected[projected.condition.eq(condition)]
        part=part.iloc[rng.permutation(len(part))]
        im=ax.scatter(part.umap_1,part.umap_2,c=part.direction_score,cmap='RdBu_r',vmin=-1,vmax=1,s=3,alpha=.8,linewidths=0)
        ax.set(title=condition.replace('_',' · ').upper(),xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Fitted linear correlation direction · original UMAP coordinates',fontsize=17)
    fig.subplots_adjust(left=.06,right=.86,top=.9,bottom=.12,wspace=.15,hspace=.25)
    fig.colorbar(im,cax=fig.add_axes([.9,.27,.018,.47]),label='Linear score in predicted-correlation units',extend='both')
    fig.text(.07,.035,'All-neuron fitted 128D ridge direction, separately per condition. Descriptive projection; this panel is not held-out prediction.\n'
             'The direction was fitted to neuron-mean embeddings, then applied to each trial embedding. Per-trial scores are not validated correlations.',fontsize=9)
    fig.savefig(output/'umap_fitted_correlation_direction.png',dpi=180);plt.close(fig)
