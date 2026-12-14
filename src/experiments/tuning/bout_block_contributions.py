"""Choice-specific temporal groups from held-out embedding readout contributions."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def run(cfg):
    source = Path(cfg.source)
    previous = Path(cfg.output)/'neuron_contributions'
    output = previous/'block_groups'
    output.mkdir(exist_ok=True)
    sessions = [('dec10','December 10',source)] + [(s.name,s.label,Path(cfg.embedding_root)/s.name) for s in cfg.sessions]
    summaries, all_details, all_membership, all_retention = [], [], [], []
    for name,label,path in sessions:
        trials,units = pd.read_csv(path/'trials.csv'),pd.read_csv(path/'units.csv')
        if name == 'dec10':
            with np.load(source/'task_decoding/cache/held_out_predictions.npz') as c:
                np.testing.assert_array_equal(c['trial_ids'],trials.stored_trial_index)
                rows=c['point_trial_rows']
                unit_rows=pd.Index(units.id).get_indexer(c['point_unit_ids'])
                ti=list(c['target_names']).index('current_outcome')
                mi=list(c['models']).index('embedding')
                prediction=c['prediction'][ti,mi].astype(float)
                folds=c['outer_fold']+1
        else:
            with np.load(previous/'cache'/f'{name}_held_out.npz') as c:
                np.testing.assert_array_equal(c['trial_ids'],trials.stored_trial_index)
                rows,unit_rows,prediction=c['rows'],c['unit_rows'],c['prediction']
            saved=pd.read_csv(Path(cfg.output)/'within_session'/f'{name}_trial_predictions.csv')
            np.testing.assert_array_equal(saved.stored_trial_index,trials.stored_trial_index)
            folds=saved.fold.to_numpy()
        if (unit_rows<0).any():
            raise ValueError('Missing unit mapping')
        n=len(trials)
        target=trials.rewarded.to_numpy(float)
        choice=trials.animal_response.to_numpy(int)
        scores=np.full((n,len(units)),np.nan)
        scores[rows,unit_rows]=prediction
        counts=np.bincount(rows,minlength=n)
        sums=np.bincount(rows,weights=prediction,minlength=n)
        if (counts<2).any():
            raise ValueError('Need two active embeddings per trial')
        population=sums/counts
        details=[]
        for side,side_label in [(0,'Left'),(1,'Right')]:
            for fold in range(1,6):
                take=(choice==side)&(folds==fold)
                outcomes=target[take]
                valid_block=min(np.sum(outcomes==0),np.sum(outcomes==1))>=5
                base_auc=roc_auc_score(outcomes,population[take]) if valid_block else np.nan
                for j,unit in units.iterrows():
                    active=np.isfinite(scores[:,j])
                    use=take&active
                    nr,no=int(target[use].sum()),int((target[use]==0).sum())
                    coverage=use.sum()/take.sum() if take.any() else 0
                    eligible=valid_block and min(nr,no)>=5 and coverage>=.5
                    delta_error,delta_auc=np.nan,np.nan
                    if eligible:
                        omitted=population.copy()
                        omitted[use]=(sums[use]-scores[use,j])/(counts[use]-1)
                        errors=(omitted-target)**2-(population-target)**2
                        delta_error=.5*(errors[take&(target==0)].mean()+errors[take&(target==1)].mean())
                        delta_auc=base_auc-roc_auc_score(outcomes,omitted[take])
                    details.append(dict(session=name,choice=side_label,block=fold,unit_id=int(unit.id),
                        region=unit.brain_region,cell_label=unit.label,quality=unit.decoder_label,
                        block_trials=int(take.sum()),active_trials=int(use.sum()),reward_trials=nr,omission_trials=no,
                        active_fraction=coverage,eligible=eligible,population_auc=base_auc,
                        delta_balanced_mse=delta_error,delta_auc=delta_auc,
                        center_minute=trials.goCue_start_time[folds==fold].mean()/60))
        detail=pd.DataFrame(details)
        detail['contribution_percentile']=np.nan
        detail['top20_positive']=False
        for _,group in detail.loc[detail.eligible].groupby(['choice','block']):
            percentile=(rankdata(group.delta_balanced_mse,method='average')-.5)/len(group)
            detail.loc[group.index,'contribution_percentile']=percentile
            detail.loc[group.index,'top20_positive']=(percentile>=.8)&(group.delta_balanced_mse>0)
        membership,retention=[],[]
        orders={}
        for side in ['Left','Right']:
            part=detail.loc[detail.choice.eq(side)]
            for unit_id,group in part.groupby('unit_id'):
                usable=group.loc[group.eligible]
                positive=usable.loc[usable.delta_balanced_mse>0]
                if len(usable)<2:
                    category='Insufficient blocks';best=7
                elif positive.empty:
                    category='No positive contribution';best=6
                else:
                    best=int(positive.sort_values(['contribution_percentile','delta_balanced_mse'],ascending=False).iloc[0].block)
                    category=f'Best rank in block {best}'
                membership.append(dict(session=name,choice=side,unit_id=int(unit_id),group=category,best_block=best,
                    eligible_blocks=len(usable),top20_blocks=int(group.top20_positive.sum()),
                    max_percentile=usable.contribution_percentile.max()))
            members=pd.DataFrame(membership)
            orders[side]=members.loc[members.choice.eq(side)&members.best_block.le(6)].sort_values(
                ['best_block','max_percentile','unit_id'],ascending=[True,False,True])
            for a in range(1,6):
                for b in range(1,6):
                    ga,gb=part.loc[part.block.eq(a)].set_index('unit_id'),part.loc[part.block.eq(b)].set_index('unit_id')
                    common=ga.index[ga.eligible & gb.eligible]
                    top_a=set(ga.loc[common].index[ga.loc[common].top20_positive])
                    top_b=set(gb.loc[common].index[gb.loc[common].top20_positive])
                    overlap=len(top_a&top_b)
                    retention.append(dict(session=name,choice=side,from_block=a,to_block=b,common_eligible=len(common),
                        source_top=len(top_a),target_top=len(top_b),overlap=overlap,
                        retention=overlap/len(top_a) if top_a else np.nan,
                        jaccard=overlap/len(top_a|top_b) if top_a|top_b else np.nan))
            available=[b for b,g in part.groupby('block') if g.eligible.any()]
            first,last=available[0],available[-1]
            comparison=next(r for r in retention if r['choice']==side and r['from_block']==first and r['to_block']==last)
            summaries.append(dict(session=name,choice=side,first_block=first,last_block=last,
                eligible_grouped=len(orders[side]),early_top=comparison['source_top'],late_overlap=comparison['overlap'],
                early_to_late_retention=comparison['retention']))
        members=pd.DataFrame(membership)
        ret=pd.DataFrame(retention)
        detail.to_csv(output/f'{name}_block_contributions.csv',index=False)
        members.to_csv(output/f'{name}_groups.csv',index=False)
        ret.to_csv(output/f'{name}_top20_retention.csv',index=False)
        plot(detail,orders,label,output/f'{name}_block_groups.png')
        plot_retention(ret,label,output/f'{name}_retention.png')
        all_details.append(detail);all_membership.append(members);all_retention.append(ret)
        print(f'{label}: completed block-specific choice groups.',flush=True)
    pd.concat(all_details).to_csv(output/'all_block_contributions.csv',index=False)
    pd.concat(all_membership).to_csv(output/'all_groups.csv',index=False)
    pd.DataFrame(summaries).to_csv(output/'summary.csv',index=False)
    plot_summary(pd.concat(all_retention),sessions,output/'contributor_retention_overview.png')
    (output/'methods.txt').write_text(
        'Choice-specific contribution evaluated within each of five original held-out blocks, using existing nested-CV shared outcome decoders.\n'
        'Not new choice-specific fitting. All predictions are held-out for the evaluated trials.\n'
        'Remove one unit score from the population average and reaverage remaining active scores. Encoder/decoder unchanged.\n'
        'Primary contribution: increase in balanced MSE = half omission MSE increase + half reward MSE increase. Positive means useful.\n'
        'Also report population AUC decrease on identical block/choice trials. Nonactive trials unchanged by removal.\n'
        'Eligible unit/block/choice: active in >=50% of trials and >=5 reward and >=5 omission trials.\n'
        'Percentile ranks computed among eligible units within each block and choice; top20 requires percentile>=0.8 and positive contribution.\n'
        'Groups: block of highest contribution percentile among positive blocks, with >=2 eligible blocks; fixed row order across time.\n'
        'Units without positive contribution form a separate group; units with <2 eligible blocks excluded from heatmaps but saved.\n'
        'Left/right grouped separately. This descriptive grouping guarantees a best block and is not a test for temporal specialization.\n'
        'Retention: fraction of source-block top20 units also top20 in destination, restricted to units eligible in both.\n'
        'No significance claims: selection and inspection use the same evaluation observations; ranks can change from noise or ties.\n'
        'Blocks use different trained decoders. Differences may reflect decoders, shared population/task changes, or neuron-specific changes.\n'
        'Population-contextual embeddings; readout omission is not removal of neural input or causal importance.\n')
    print(pd.DataFrame(summaries).round(3).to_string(index=False))


def plot(detail,orders,label,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,11))
    limit=max(float(detail.delta_balanced_mse.abs().quantile(.98)),1e-12)
    for col,side in enumerate(['Left','Right']):
        order=orders[side]
        data=detail.loc[detail.choice.eq(side)]
        for row,field in enumerate(['contribution_percentile','delta_balanced_mse']):
            matrix=data.pivot(index='unit_id',columns='block',values=field).reindex(order.unit_id)
            cmap=plt.get_cmap('viridis' if row==0 else 'RdBu_r').copy();cmap.set_bad('#d0d0d0')
            im=axes[row,col].imshow(matrix,aspect='auto',interpolation='nearest',cmap=cmap,
                                    vmin=0 if row==0 else -limit,vmax=1 if row==0 else limit)
            ticks=[];labels=[]
            offset=0
            for group,g in order.groupby('best_block',sort=False):
                ticks.append(offset+(len(g)-1)/2)
                labels.append(f'Best B{group} (n={len(g)})' if group<=5 else f'No positive (n={len(g)})')
                offset+=len(g)
                if offset<len(order):axes[row,col].axhline(offset-.5,color='black',lw=.7)
            axes[row,col].set_yticks(ticks,labels,fontsize=8)
            times=data.groupby('block').center_minute.first()
            axes[row,col].set_xticks(range(5),[f'B{i}\n{t:.0f} min' for i,t in times.items()])
            axes[row,col].set_title(f'{side} choice · '+('contribution percentile' if row==0 else 'actual contribution'))
            cb=fig.colorbar(im,ax=axes[row,col],fraction=.045,pad=.03)
            cb.set_label('1 = highest within block' if row==0 else 'Balanced MSE increase when unit score removed',fontsize=9)
    fig.suptitle(f'{label} · Neurons grouped by their best-ranked time block',fontsize=17)
    fig.tight_layout(rect=(0,.11,1,.94),h_pad=2,w_pad=2)
    fig.text(.03,.025,'Same neuron order in upper/lower panels for each choice; left/right have separate groupings. Gray: insufficient trials.\n'
             'Positive error increase means removing that embedding score hurts prediction. Color limits clip the largest 2% of absolute effects.\n'
             'Groups are exploratory, selected on these held-out scores; a best block alone does not establish temporal specialization.',fontsize=9.5)
    fig.savefig(destination,dpi=180);plt.close(fig)


def plot_retention(retention,label,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,5))
    for ax,side in zip(axes,['Left','Right']):
        matrix=retention.loc[retention.choice.eq(side)].pivot(index='from_block',columns='to_block',values='retention')
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis')
        ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6))
        ax.set(title=side,xlabel='Later/comparison block',ylabel='Reference block')
        for i in range(5):
            for j in range(5):
                v=matrix.iloc[i,j]
                if np.isfinite(v):ax.text(j,i,f'{v:.0%}',ha='center',va='center',color='white' if v<.55 else 'black')
    fig.suptitle(f'{label} · Retention of top-20% positive contributors')
    fig.tight_layout(rect=(0,.08,.9,.93))
    fig.colorbar(im,cax=fig.add_axes([.92,.22,.015,.55]))
    fig.text(.03,.02,'Only neurons eligible in both blocks. Descriptive overlap; no independence or significance assumed.',fontsize=9)
    fig.savefig(destination,dpi=180);plt.close(fig)


def plot_summary(retention,sessions,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharey=True)
    for ax,(name,label,_) in zip(axes.ravel(),sessions):
        for side,color in [('Left','#3274a1'),('Right','#b65092')]:
            data=retention.loc[retention.session.eq(name)&retention.choice.eq(side)]
            first=data.loc[data.source_top.gt(0),'from_block'].min()
            data=data.loc[data.from_block.eq(first)]
            ax.plot(data.to_block,data.retention,'o-',color=color,label=f'{side} · reference B{first}')
        ax.set(title=label,xlabel='Held-out chronological block',ylabel='Fraction of early top contributors retained',ylim=(-.03,1.05),xticks=range(1,6))
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Do early top contributors remain top contributors later?',fontsize=17)
    fig.tight_layout(rect=(0,.09,1,.94))
    fig.text(.03,.025,'Top 20% by positive outcome-balanced prediction-error contribution, separately by choice.\n'
             'Eligibility matched for each block pair; changing membership can reflect noise, decoder changes, or changing neural information.',fontsize=10)
    fig.savefig(destination,dpi=180);plt.close(fig)
