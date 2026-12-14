"""Exploratory feature-to-PC prediction with session- and animal-grouped splits."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

from src.embeddings.neuron_pc_features import extract


def predict_folds(x, y, splits, single=False):
    predictions = np.empty_like(y)
    fold_rows = []
    for fold, (train, test) in enumerate(splits):
        mean, scale = y[train].mean(0), y[train].std(0)
        regressor = make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
                                 ExtraTreesRegressor(n_estimators=64 if single else 200,
                                                     min_samples_leaf=15 if single else 8,
                                                     max_depth=5 if single else None,
                                                     max_features=1.0,random_state=0,n_jobs=1 if single else 4))
        regressor.fit(x[train],(y[train]-mean)/scale)
        predictions[test] = regressor.predict(x[test])*scale+mean
        scores = r2_score(y[test],predictions[test],multioutput='raw_values')
        fold_rows.extend(dict(fold=fold,pc=i+1,r2=score,n_test=len(test)) for i,score in enumerate(scores))
    return predictions,fold_rows


def plot_region(frame, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {'CP':'#CC9A20','ACB':'#41566D'}
    order = np.random.default_rng(0).permutation(len(frame))
    fig,axes = plt.subplots(1,3,figsize=(15,5))
    for ax,(x,y) in zip(axes,[(1,2),(3,4),(5,6)]):
        ax.scatter(frame[f'umap_{x}'].iloc[order],frame[f'umap_{y}'].iloc[order],
                   c=frame.ccf_acronym.iloc[order].map(colors),s=15,alpha=.85,linewidths=0)
        ax.set(xlabel=f'UMAP {x}',ylabel=f'UMAP {y}',xticks=[],yticks=[])
        ax.spines[['top','right']].set_visible(False)
    handles=[Line2D([],[],marker='o',linestyle='',color=color,label=f'{region} ({frame.ccf_acronym.eq(region).sum()})')
             for region,color in colors.items()]
    axes[-1].legend(handles=handles,loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
    fig.suptitle('Session + rate residuals · CP versus ACB',fontsize=19,weight='bold')
    fig.text(.055,.035,'Same saved six-dimensional UMAP; coordinates unchanged. 1,012 neurons · rate-matched nuCLR · April 8 excluded.',fontsize=10,color='#526171')
    fig.subplots_adjust(left=.055,right=.88,top=.84,bottom=.16,wspace=.25)
    fig.savefig(output/'umap_cp_acb.png',dpi=180,facecolor='white')
    plt.close(fig)


def plot_isi_umap(session_diagnostic, feature_screen, output):
    """Color the saved two-dimensional joint-residual UMAP by ISI CV and CV2."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    coordinates=pd.read_csv(Path(session_diagnostic)/'umap_coordinates.csv')
    frame=coordinates.query('model == "Rate-matched" and stage == "Session + rate"').copy()
    features=pd.read_csv(Path(feature_screen)/'neuron_features.csv')
    keys=['recording_id','source_unit_row']
    frame=frame.merge(features[keys+['isi_cv','isi_cv2']],on=keys,how='left',validate='one_to_one',indicator=True)
    if len(frame)!=1012 or not frame['_merge'].eq('both').all():
        raise ValueError('Expected all 1012 joint-residual neurons with matched ISI features')
    if not np.isfinite(frame[['umap_1','umap_2']]).all().all():
        raise ValueError('Nonfinite saved UMAP coordinates')
    shuffled=frame.iloc[np.random.default_rng(0).permutation(len(frame))]
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for ax,field,title in zip(axes,['isi_cv','isi_cv2'],['ISI CV','ISI CV2']):
        valid=np.isfinite(shuffled[field].to_numpy())
        values=shuffled.loc[valid,field]
        if len(values)==0 or (values<0).any() or (field=='isi_cv2' and (values>2+1e-10).any()):
            raise ValueError(f'Invalid {field} values')
        if (~valid).any():
            ax.scatter(shuffled.loc[~valid,'umap_1'],shuffled.loc[~valid,'umap_2'],
                       color='#C8CDD3',s=16,linewidths=0,label='Missing')
            ax.legend(frameon=False)
        points=ax.scatter(shuffled.loc[valid,'umap_1'],shuffled.loc[valid,'umap_2'],
                          c=values,s=16,alpha=.9,linewidths=0,cmap='viridis',
                          norm=Normalize(float(values.min()),float(values.max())))
        fig.colorbar(points,ax=ax,fraction=.045,pad=.03,label=f'{title} (dimensionless)')
        ax.set(title=title,xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
        ax.spines[['top','right']].set_visible(False)
        print(f'{title}: {len(values)} finite values, range {values.min():.3f}–{values.max():.3f}',flush=True)
    fig.suptitle('nuCLR · session + rate residuals · CV and CV2',fontsize=19,weight='bold',y=.98)
    fig.text(.5,.92,'Saved two-dimensional UMAP · 1,012 CP/ACB neurons · identical coordinates in both panels',
             ha='center',fontsize=11)
    fig.text(.06,.035,'CV = SD(ISI) / mean(ISI). CV2 = mean[2 × |ISI next − ISI| / (ISI next + ISI)].\n'
             'ISIs measured within sampled 20 s windows; gaps are not bridged. Full linear color ranges; no neuron filtering or UMAP refit.',
             fontsize=10,color='#526171')
    fig.subplots_adjust(left=.06,right=.97,top=.84,bottom=.18,wspace=.25)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=180,facecolor='white',bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {output}',flush=True)


def plot_screen(scores, family_scores, frame, features, output):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    top = scores.groupby('feature').r2.max().nlargest(24).index
    heat = scores.pivot(index='feature',columns='pc',values='r2').loc[top]
    fig,ax=plt.subplots(figsize=(11,12))
    vmax=max(.2, float(heat.max().max()))
    im=ax.imshow(heat.to_numpy(),aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-.2,vcenter=0,vmax=vmax))
    ax.set_xticks(range(4),[f'PC {i}' for i in range(1,5)])
    labels=[name.replace('_',' ') for name in heat.index]
    ax.set_yticks(range(len(heat)),labels)
    for i in range(len(heat)):
        for j in range(4):
            value=heat.iloc[i,j]
            ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=9,
                    color='white' if value>.65*vmax or value<-.13 else '#25323D')
    fig.colorbar(im,ax=ax,fraction=.045,pad=.03,label='Held-out-session R² (negative = worse than pooled mean)')
    fig.suptitle('Features predicting the first four residual PCs',fontsize=18,weight='bold')
    fig.text(.40,.935,'Top 24 individual features · nonlinear prediction · 5 session-grouped folds',ha='center',fontsize=10)
    fig.text(.04,.025,'Each row is a separate feature-to-PC model. No claim of causality or independent contribution.\n'
             'Feature preprocessing and prediction fit on training folds. The existing residuals and PCA remain fixed across this exploratory screen.\n'
             'Repeated/similar features can rank together. No p-value threshold or feature-specific tuning; neurons come from the training cohort.',fontsize=9,color='#526171')
    fig.subplots_adjust(left=.36,right=.90,top=.91,bottom=.10)
    fig.savefig(output/'individual_feature_prediction.png',dpi=170,facecolor='white');plt.close(fig)

    heat=family_scores.query('split == "Session"').pivot(index='features',columns='pc',values='r2')
    order=[name for name in ['Rate level','Spike variability','Population coupling','Anatomy','Waveform','Quality',
                             'Task response','Cell type','All except rate','All features'] if name in heat.index]
    heat=heat.loc[order]
    fig,ax=plt.subplots(figsize=(10,7))
    im=ax.imshow(heat,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-.2,vcenter=0,vmax=max(.2,float(heat.max().max()))))
    ax.set_xticks(range(4),[f'PC {i}' for i in range(1,5)]);ax.set_yticks(range(len(heat)),heat.index)
    for i in range(len(heat)):
        for j in range(4):
            ax.text(j,i,f'{heat.iloc[i,j]:.2f}',ha='center',va='center',fontsize=10,
                    color='white' if heat.iloc[i,j]>.6 or heat.iloc[i,j]<-.13 else '#25323D')
    fig.colorbar(im,ax=ax,fraction=.045,pad=.03,label='Held-out-session R²')
    fig.suptitle('Feature families · joint prediction within each family',fontsize=17,weight='bold')
    fig.text(.08,.025,'Same five session-grouped folds, four standardized training targets, 200-tree ExtraTrees models.\n'
             'All except rate excludes the Rate level family; other features can still carry rate information.',fontsize=10,color='#526171')
    fig.subplots_adjust(left=.27,right=.9,top=.88,bottom=.15)
    fig.savefig(output/'feature_family_prediction.png',dpi=170,facecolor='white');plt.close(fig)

    fig,axes=plt.subplots(1,4,figsize=(18,4.5))
    for i,ax in enumerate(axes):
        best=scores.query('pc == @i+1').sort_values('r2',ascending=False).iloc[0]
        x=pd.to_numeric(features[best.feature],errors='coerce').to_numpy()
        if not np.isfinite(x).any():
            categories=pd.Categorical(features[best.feature])
            x=categories.codes.astype(float)+np.random.default_rng(0).uniform(-.15,.15,len(frame))
            ax.set_xticks(range(len(categories.categories)),categories.categories,rotation=20)
        ax.scatter(x,frame[f'pc_{i+1}'],s=9,alpha=.55,c='#27877E',linewidths=0)
        ax.set(xlabel=best.feature.replace('_',' '),ylabel=f'PC {i+1}',title=f'PC {i+1} · single-feature CV R²={best.r2:.2f}')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Top individual feature for each PC · observed associations',fontsize=17,weight='bold')
    fig.subplots_adjust(left=.055,right=.98,bottom=.19,top=.80,wspace=.30)
    fig.savefig(output/'top_feature_scatter.png',dpi=170,facecolor='white');plt.close(fig)


def run(components, identity, data_root, output):
    components,identity,data_root,output=map(Path,[components,identity,data_root,output])
    frame=pd.read_csv(components/'neuron_coordinates.csv',dtype={'animal':str})
    if len(frame)!=1012 or frame[['recording_id','source_unit_row']].duplicated().any():
        raise ValueError('Expected 1012 unique neurons in the existing joint residual PCA')
    original=pd.read_csv(identity/'unit_metadata.csv',dtype={'animal':str})
    aligned=frame[['recording_id','source_unit_row']].merge(original,on=['recording_id','source_unit_row'],validate='one_to_one')
    np.testing.assert_allclose(aligned.sampled_firing_rate_hz,frame.sampled_firing_rate_hz)
    output.mkdir(parents=True,exist_ok=False)
    plot_region(frame,output)
    features,families=extract(frame,identity,data_root)
    features.to_csv(output/'neuron_features.csv',index=False)
    screen(frame,features,families,output,components,identity,data_root)


def screen(frame,features,families,output,components,identity,data_root):
    """Score an extracted feature table; reusable without repeating spike reads."""
    audit=[]; retained=[]
    for name,family in families.items():
        values=features[name]
        coverage=values.notna().mean()
        sessions=features.loc[values.notna(),'recording_id'].nunique()
        keep=coverage>=.75 and sessions>=8 and values.nunique()>1
        audit.append(dict(feature=name,family=family,coverage=coverage,sessions=sessions,unique_values=values.nunique(),retained=keep))
        if keep: retained.append(name)
    pd.DataFrame(audit).to_csv(output/'feature_coverage.csv',index=False)
    y=frame[[f'pc_{i}' for i in range(1,5)]].to_numpy()
    splits=list(GroupKFold(5).split(y,groups=frame.recording_id))
    animal_splits=list(LeaveOneGroupOut().split(y,groups=frame.animal))
    split_table=frame[['recording_id','source_unit_row','animal']].copy()
    for name,parts in [('session_fold',splits),('animal_fold',animal_splits)]:
        for fold,(_,test) in enumerate(parts): split_table.loc[test,name]=fold
    split_table.to_csv(output/'prediction_folds.csv',index=False)
    designs={name:pd.get_dummies(features[[name]],dtype=float).to_numpy(float) for name in retained}
    results=[];fold_records=[]
    print(f'Screening {len(retained)} features; {len(families)-len(retained)} excluded for missingness or constancy',flush=True)
    for index,name in enumerate(retained):
        prediction,folds=predict_folds(designs[name],y,splits,single=True)
        fold_records.extend(dict(feature=name,**row) for row in folds)
        r2=r2_score(y,prediction,multioutput='raw_values')
        numeric=pd.to_numeric(features[name],errors='coerce').to_numpy(float)
        valid=np.isfinite(numeric)
        for pc in range(4):
            results.append(dict(feature=name,family=families[name],pc=pc+1,r2=r2[pc],
                                pearson=pearsonr(numeric[valid],y[valid,pc]).statistic if valid.sum()>10 and np.std(numeric[valid])>0 else np.nan,
                                spearman=spearmanr(numeric[valid],y[valid,pc]).statistic if valid.sum()>10 and np.std(numeric[valid])>0 else np.nan))
        if (index+1)%10==0: print(f'  Screened {index+1}/{len(retained)} features',flush=True)
    scores=pd.DataFrame(results);scores.to_csv(output/'individual_feature_scores.csv',index=False)
    pd.DataFrame(fold_records).to_csv(output/'individual_feature_fold_scores.csv',index=False)
    bundles={family:[name for name in retained if families[name]==family] for family in sorted(set(families.values()))}
    bundles={family:names for family,names in bundles.items() if names}
    bundles['All features']=retained
    bundles['All except rate']=[name for name in retained if families[name]!='Rate level']
    bundle_rows=[];bundle_folds=[];predictions=[]
    for name,names in bundles.items():
        x=np.column_stack([designs[n] for n in names])
        for split,parts in [('Session',splits),('Animal',animal_splits)] if name=='All features' else [('Session',splits)]:
            prediction,folds=predict_folds(x,y,parts)
            bundle_folds.extend(dict(features=name,split=split,**row) for row in folds)
            r2=r2_score(y,prediction,multioutput='raw_values')
            for pc in range(4):
                bundle_rows.append(dict(features=name,n_features=len(names),split=split,pc=pc+1,r2=r2[pc]))
                predictions.append(frame[['recording_id','source_unit_row']].assign(features=name,split=split,pc=pc+1,
                                                                                  observed=y[:,pc],predicted=prediction[:,pc]))
            print(f'{name}, held-out {split}: '+', '.join(f'PC{i+1} {v:.3f}' for i,v in enumerate(r2)),flush=True)
    family_scores=pd.DataFrame(bundle_rows)
    family_scores.to_csv(output/'feature_family_scores.csv',index=False)
    pd.DataFrame(bundle_folds).to_csv(output/'feature_family_fold_scores.csv',index=False)
    pd.concat(predictions).to_csv(output/'feature_family_predictions.csv',index=False)
    plot_screen(scores,family_scores,frame,features,output)
    (output/'methods.txt').write_text(
        f'Components: {components.resolve()}\nIdentity analysis: {identity.resolve()}\nH5 root: {data_root.resolve()}\n'
        'Targets: fixed first four PCs of existing session + rate residuals; rate-matched nuCLR. No new PCA/UMAP fit.\n'
        'Features use raw H5 metadata and exactly the source-clock 20 s windows used to pool encoder embeddings.\n'
        'Fano=variance/mean count; CV=std/mean; silent fraction, autocorrelation and count summaries use the stated bin size.\n'
        'ISI calculations never cross sampled-window boundaries. CV2 averages 2|ISI_next-ISI|/(ISI_next+ISI).\n'
        'Population coupling is count correlation with all other selected neurons, excluding self, at 1 s / 100 ms.\n'
        'Task response=0..1 s rate minus -0.5..0 s rate around cue or recorded outcome (+reward_delay).\n'
        'Only valid responded, non-auto-water trials, outcome >= cue, complete event windows in retained behavior and before trial stop.\n'
        'Task condition means require >=10 trials; left/right compares post-outcome baseline-subtracted rates. These are descriptive, not isolated causal effects.\n'
        'Feature retention: >=75% finite/nonmissing neurons, >=8 sessions, >1 value; missing/constant features audited.\n'
        'Individual model: ExtraTrees 64 trees, min leaf 15, max depth 5; family models: 200 trees, min leaf 8.\n'
        'All models use seed 0, all features per split, four targets standardized using training fold only.\n'
        'Categorical fields use fixed one-hot categories; numeric median imputation and missing indicators fit on training fold.\n'
        'Main CV: GroupKFold(5) by recording; combined model also leave-one-animal-out (4 folds). No feature-specific tuning.\n'
        'R² is pooled out-of-fold prediction of each signed PC coordinate, not |PC|, PC variance, or reverse decoding.\n'
        'Fixed representation and PCA use the full training cohort; held-out feature prediction does not establish encoder generalization.\n'
        'Exploratory ranking, no significance claims. Correlated features are not independent explanations; associations are not causal.\n'
        'All except rate removes only the Rate level family; other statistics can still encode rate.\n'
        'CP/ACB panel uses unchanged saved six-dimensional UMAP coordinates.\n')
    print(scores.sort_values('r2',ascending=False).groupby('pc',sort=True).head(3).sort_values(['pc','r2'],ascending=[True,False]).to_string(index=False),flush=True)
    print(f'Completed feature screen: {output}',flush=True)
