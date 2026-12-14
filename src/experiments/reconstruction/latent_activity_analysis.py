"""Activity colors and rate associations for saved reconstruction representations."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from omegaconf import OmegaConf

from src.experiments.reconstruction.shared_latent_maps import plot_metadata


def numeric_panel(ax, xy, values, label, *, log=False, signed=False, maximum=None):
    values = np.asarray(values)
    maximum = float(np.max(values)) if maximum is None else maximum
    if signed:
        limit = max(float(np.max(np.abs(values))), 1e-8)
        norm, cmap, colors = TwoSlopeNorm(vcenter=0., vmin=-limit, vmax=limit), 'coolwarm', values
    else:
        norm = Normalize(0, np.log1p(maximum) if log else maximum)
        cmap, colors = 'viridis', np.log1p(values) if log else values
    size = 11 if len(values) < 2000 else (5 if len(values) < 10000 else 1)
    ax.scatter(*xy.T, c=colors, cmap=cmap, norm=norm, s=size, alpha=.75, linewidths=0)
    bar = ax.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=.045, pad=.025)
    if log:
        ticks = np.array([0, 1, 3, 10, 30, 100, 300])
        ticks = ticks[ticks <= maximum]
        bar.set_ticks(np.log1p(ticks), labels=[str(t) for t in ticks])
    bar.set_label('Hz / neuron (log colors)' if log else ('Hz' if signed else label))
    ax.set_title(label)


def region_panel(ax, xy, frame):
    for region, color in [('CP', '#3976af'), ('ACB', '#e68a37')]:
        selected = frame.region.eq(region).to_numpy()
        ax.scatter(*xy[selected].T, color=color, s=13, alpha=.8, linewidths=0, label=f'{region} ({selected.sum()})')
    ax.set_title('Anatomical region'); ax.legend(frameon=False)


def finish(fig, axes, output, title, note, xlabel='UMAP 1', ylabel='UMAP 2'):
    for ax in np.asarray(axes).flat:
        ax.set(xlabel=xlabel, ylabel=ylabel)
        if xlabel == 'UMAP 1': ax.set(xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(title, fontsize=17, weight='bold')
    fig.text(.05, .015, note, fontsize=9, color='#526171')
    fig.tight_layout(rect=(0, .065, 1, .94))
    fig.savefig(output, dpi=180, facecolor='white'); plt.close(fig)


def activity_tables(source, cfg):
    neurons, trials, identities, states, spikes = [], [], [], [], {}
    duration = float(cfg.data.response_stop_s-cfg.data.response_start_s)
    maps = source/'joint_neuron_latent_maps'
    old_neurons = pd.read_csv(maps/'neuron_umap_coordinates.csv')
    old_trials = pd.read_csv(source/'trial_latent_analysis'/f'epoch_{cfg.epochs:03d}'/'trial_coordinates.csv')
    for item in pd.read_csv(source/'recordings.csv').itertuples():
        units = pd.read_csv(source/'recordings'/item.session/'units.csv')
        table = pd.read_csv(source/'recordings'/item.session/'trials.csv')
        with np.load(source/'cache'/f'{item.session}.npz') as data:
            counts = data['counts'].sum(-1, dtype=np.float64)
        np.testing.assert_array_equal(counts, np.rint(counts))
        if counts.shape != (len(table), len(units)): raise ValueError('Trial/unit count mismatch')
        spikes[item.session] = counts.astype(np.int64)
        reward = table.rewarded.to_numpy() == 1
        if not reward.any() or reward.all(): raise ValueError('Both outcomes are required')
        n = pd.DataFrame(dict(session=item.session, unit_id=units.id, source_unit_row=units.source_unit_row,
            reward_rate_hz=counts[reward].mean(0)/duration,
            omission_rate_hz=counts[~reward].mean(0)/duration,
            trial_mean_rate_hz=counts.mean(0)/duration,
            reward_trials=reward.sum(), omission_trials=(~reward).sum()))
        n['rate_change_hz'] = n.reward_rate_hz-n.omission_rate_hz
        n = n.merge(old_neurons, on=['session','unit_id','source_unit_row'], validate='one_to_one', sort=False)
        if len(n) != len(units): raise ValueError('Missing neuron UMAP metadata')
        neurons.append(n)
        t = table[['trial_row','stored_trial_index','condition']].copy()
        t['session'] = item.session
        t['population_rate_hz'] = counts.mean(1)/duration
        t['active_neurons'] = (counts > 0).sum(1)
        t['active_fraction'] = t.active_neurons/len(units)
        t['recorded_neurons'] = len(units)
        t = t.merge(old_trials[['session','trial_row','stored_trial_index','umap_1','umap_2']],
            on=['session','trial_row','stored_trial_index'], validate='one_to_one', sort=False)
        if len(t) != len(table): raise ValueError('Missing trial UMAP metadata')
        trials.append(t)
        with np.load(source/'epochs'/f'epoch_{cfg.epochs:02d}'/f'{item.session}_embeddings.npz') as z:
            identities.append(z['static_embeddings'].copy()); states.append(z['trial_latents'].copy())
    return pd.concat(neurons, ignore_index=True), pd.concat(trials, ignore_index=True), np.concatenate(identities), np.concatenate(states), spikes


def rate_prediction(values, rates, sessions):
    """Held-out-session predictions; all rate transforms are fitted on training sessions."""
    predictions = np.zeros_like(values)
    for train, test in LeaveOneGroupOut().split(rates, groups=sessions):
        model = make_pipeline(SplineTransformer(n_knots=5, degree=3), StandardScaler(), Ridge(alpha=1.))
        model.fit(rates[train], values[train]); predictions[test] = model.predict(rates[test])
    total = ((values-values.mean(0))**2).sum()
    return 1-float(((values-predictions)**2).sum()/total), predictions


def neuron_pca(frame, values, output):
    pca = PCA(svd_solver='full')
    scores = pca.fit_transform(values)
    variance = pca.explained_variance_ratio_
    pd.DataFrame(dict(pc=np.arange(1,len(variance)+1), variance_explained=variance,
                      cumulative_variance=variance.cumsum())).to_csv(output/'neuron_pca_variance.csv', index=False)
    fields = ['firing_rate_hz','trial_mean_rate_hz','reward_rate_hz','omission_rate_hz','rate_change_hz']
    names = ['Full-session FR','Trial mean FR','Reward FR','Omission FR','Reward − omission']
    rows = []
    for j in range(8):
        for field in fields:
            a, b = pd.Series(scores[:,j]), frame[field]
            # Center ranks within session to check that pooled associations are not only session offsets.
            ar = a.groupby(frame.session).rank(); br = b.groupby(frame.session).rank()
            ar -= ar.groupby(frame.session).transform('mean'); br -= br.groupby(frame.session).transform('mean')
            rows.append(dict(pc=j+1,variable=field,spearman=float(spearmanr(a,b).statistic),
                             within_session_rank_correlation=float(np.corrcoef(ar,br)[0,1])))
    correlations = pd.DataFrame(rows)
    correlations.to_csv(output/'neuron_pc_rate_correlations.csv',index=False)
    prediction_rows = []
    for label, columns in [('Full-session mean FR', ['firing_rate_hz']),
                           ('Trial mean FR', ['trial_mean_rate_hz']),
                           ('Reward and omission FR', ['reward_rate_hz','omission_rate_hz'])]:
        rates = np.log1p(frame[columns].to_numpy())
        explained, predicted = rate_prediction(values, rates, frame.session.to_numpy())
        predicted_scores = pca.transform(predicted)
        pc_r2 = 1-((scores[:,:4]-predicted_scores[:,:4])**2).sum(0)/((scores[:,:4]-scores[:,:4].mean(0))**2).sum(0)
        prediction_rows.append(dict(predictors=label, held_out='session', latent_variance_explained=explained,
                                    **{f'pc{j+1}_r2': v for j,v in enumerate(pc_r2)}))
    prediction = pd.DataFrame(prediction_rows)
    prediction.to_csv(output/'neuron_rate_prediction.csv',index=False)
    for j in range(8): frame[f'pc{j+1}'] = scores[:,j]
    frame.to_csv(output/'neuron_activity_coordinates.csv',index=False)
    fig, axes = plt.subplots(1,3,figsize=(17,4.8))
    axes[0].bar(np.arange(1,21),100*variance[:20],color='#3976af')
    axes[0].set(title='Variance explained: first 20 PCs',xlabel='PC',ylabel='Variance explained (%)',xticks=[1,5,10,15,20])
    axes[1].plot(np.arange(1,len(variance)+1),100*variance.cumsum(),color='#3976af')
    axes[1].set(title='Cumulative variance explained',xlabel='Number of PCs',ylabel='Cumulative variance (%)')
    matrix = correlations.pivot(index='pc',columns='variable',values='spearman')[fields].to_numpy()
    image = axes[2].imshow(matrix, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    axes[2].set(xticks=range(len(names)),xticklabels=names,yticks=range(8),yticklabels=[f'PC{i}' for i in range(1,9)],title='PC score vs rate: Spearman ρ')
    plt.setp(axes[2].get_xticklabels(),rotation=35,ha='right')
    for i in range(8):
        for j in range(len(fields)): axes[2].text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(image,ax=axes[2],fraction=.04,pad=.02)
    for ax in axes[:2]: ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Neuron latent PCA · centered 128D identities, without feature scaling',fontsize=16,weight='bold')
    fig.text(.035,.02,'PCA signs are arbitrary. Rate associations describe covariance, not causal encoding.\n'
             f'Full-session FR alone predicts {prediction.iloc[0].latent_variance_explained:.1%} of total latent variance in held-out sessions (spline + ridge).',fontsize=10)
    fig.tight_layout(rect=(0,.12,1,.93)); fig.savefig(output/'neuron_pca_summary.png',dpi=180); plt.close(fig)
    fig, axes = plt.subplots(2,3,figsize=(16,10))
    for row,(a,b) in enumerate([(0,1),(2,3)]):
        xy = scores[:,[a,b]]
        numeric_panel(axes[row,0],xy,frame.firing_rate_hz,'Full-session mean firing rate',log=True)
        numeric_panel(axes[row,1],xy,frame.rate_change_hz,'Reward − omission firing rate',signed=True)
        region_panel(axes[row,2],xy,frame)
        for ax in axes[row]:
            ax.set(xlabel=f'PC{a+1} ({variance[a]:.1%})',ylabel=f'PC{b+1} ({variance[b]:.1%})')
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Neuron PCA coordinates · firing rate and anatomy',fontsize=17,weight='bold')
    fig.tight_layout(rect=(0,0,1,.95)); fig.savefig(output/'neuron_pca_activity.png',dpi=180); plt.close(fig)
    print('Neuron rate prediction:\n'+prediction.round(4).to_string(index=False),flush=True)
    print('First four PC variance:',variance[:4],flush=True)


def trial_shapes(frame, values, output):
    fig, axes = plt.subplots(3,4,figsize=(17,12))
    metrics, directions, planes, session_names = [], [], [], []
    maximum = frame.population_rate_hz.max()
    rng = np.random.default_rng(17)
    for ax,(session,group) in zip(axes.flat,frame.groupby('session',sort=False)):
        x = values[group.index]
        pca = PCA(n_components=2, svd_solver='full').fit(x)
        local = pca.transform(x)
        rho = float(spearmanr(local[:,0],group.population_rate_hz).statistic)
        # Orientation is for display only; each session has its own PCA basis.
        if rho < 0: local[:,0] *= -1
        directions.append(pca.components_[0]*(1 if rho >= 0 else -1))
        planes.append(pca.components_.T); session_names.append(session)
        ax.scatter(*local.T,c=np.log1p(group.population_rate_hz),cmap='viridis',vmin=0,vmax=np.log1p(maximum),s=9,alpha=.75,linewidths=0)
        ax.set(title=f'{session} · {int(group.recorded_neurons.iloc[0])} neurons\n|ρ(PC1, pop FR)| = {abs(rho):.2f}',xlabel='Local PC1',ylabel='Local PC2')
        ax.spines[['top','right']].set_visible(False)
        # Unique random within-session pairs test geometry in the original 64D space.
        a,b = np.triu_indices(len(x),k=1)
        choose = rng.choice(len(a),min(20000,len(a)),replace=False); a,b=a[choose],b[choose]
        unit = x/np.linalg.norm(x,axis=1,keepdims=True)
        distances = 1-(unit[a]*unit[b]).sum(1)
        rates = np.log1p(group.population_rate_hz.to_numpy())
        fraction = group.active_fraction.to_numpy()
        metrics.append(dict(session=session,neurons=int(group.recorded_neurons.iloc[0]),trials=len(group),
            pc1_variance=pca.explained_variance_ratio_[0],pc2_variance=pca.explained_variance_ratio_[1],
            pc1_population_rate_abs_spearman=abs(rho),
            cosine_distance_rate_difference_spearman=float(spearmanr(distances,np.abs(rates[a]-rates[b])).statistic),
            cosine_distance_active_fraction_difference_spearman=float(spearmanr(distances,np.round(np.abs(fraction[a]-fraction[b]),12)).statistic)))
    axes.flat[-1].axis('off')
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,np.log1p(maximum)),cmap='viridis'),ax=axes.flat[-1],fraction=.3)
    ticks=np.array([0,1,3,10,30]); ticks=ticks[ticks<=maximum]
    bar.set_ticks(np.log1p(ticks),labels=[str(t) for t in ticks]); bar.set_label('Population FR (Hz / neuron)')
    fig.suptitle('Trial geometry within each session · local PCA, colored by population firing rate',fontsize=16,weight='bold')
    fig.text(.035,.015,'Each panel is separately centered and rotated by PCA of its original 64D trial latents; PC1 sign is oriented toward increasing population FR.\nThese local projections test recurring activity structure; they do not establish that sessions are exact rotated copies. No UMAP refitting.',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.94)); fig.savefig(output/'trial_session_local_pca.png',dpi=180); plt.close(fig)
    table=pd.DataFrame(metrics); table.to_csv(output/'trial_session_activity_geometry.csv',index=False)
    print('Trial within-session geometry:\n'+table.round(3).to_string(index=False),flush=True)
    from scipy.linalg import subspace_angles
    similarities=np.asarray(directions)@np.asarray(directions).T
    angles=np.array([[np.degrees(subspace_angles(a,b)).mean() for b in planes] for a in planes])
    comparison=[]
    for i in range(len(session_names)):
        for j in range(i+1,len(session_names)):
            comparison.append(dict(session_a=session_names[i],session_b=session_names[j],
                                   oriented_pc1_cosine=similarities[i,j],mean_two_pc_angle_degrees=angles[i,j]))
    pd.DataFrame(comparison).to_csv(output/'trial_session_axis_comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(15,7))
    for ax,matrix,title,cmap,low,high in [
        (axes[0],similarities,'Local PC1 directions: cosine similarity','coolwarm',-1,1),
        (axes[1],angles,'Local two-PC planes: mean principal angle','viridis',0,90)]:
        image=ax.imshow(matrix,cmap=cmap,vmin=low,vmax=high)
        ax.set(title=title,xticks=range(len(session_names)),yticks=range(len(session_names)),
               xticklabels=session_names,yticklabels=session_names)
        plt.setp(ax.get_xticklabels(),rotation=60,ha='right')
        fig.colorbar(image,ax=ax,fraction=.045,pad=.03)
    fig.suptitle('Compare session variation directions in the original 64D trial latent space',fontsize=15,weight='bold')
    fig.text(.05,.015,'PC1 signs point toward increasing population FR. Principal angles ignore sign and rotations within each two-PC plane.\nDifferent directions indicate session-dependent variation axes; they do not prove identical shapes related by a rigid rotation.',fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.94)); fig.savefig(output/'trial_session_axis_similarity.png',dpi=180); plt.close(fig)


def filter_joint(source, output, spikes, cfg):
    directory = source/'joint_neuron_latent_maps'
    joint = pd.read_csv(directory/'joint_umap_coordinates.csv')
    joint['window_spikes'] = -1
    for session,group in joint.groupby('session',sort=False):
        units = pd.read_csv(source/'recordings'/session/'units.csv')
        lookup = dict(zip(units.id,range(len(units))))
        columns = group.unit_id.map(lookup)
        if columns.isna().any(): raise ValueError('Unmatched joint unit IDs')
        joint.loc[group.index,'window_spikes'] = spikes[session][group.trial_row.to_numpy(),columns.to_numpy()]
    duration=float(cfg.data.response_stop_s-cfg.data.response_start_s)
    np.testing.assert_allclose(joint.window_spikes/duration,joint.firing_rate_hz,rtol=1e-10)
    cutoff = float(np.quantile(joint.window_spikes,.05))
    keep = joint.window_spikes > cutoff
    filtered=joint.loc[keep].copy()
    filtered.to_csv(output/'joint_filtered_coordinates.csv',index=False)
    summary=pd.DataFrame([dict(percentile=5,cutoff_spikes=cutoff,total_pairs=len(joint),retained_pairs=int(keep.sum()),
                               removed_pairs=int((~keep).sum()),removed_fraction=float((~keep).mean()),duration_s=duration)])
    summary.to_csv(output/'joint_filter_summary.csv',index=False)
    note=(f'Removed windows with ≤{cutoff:g} observed spikes in {duration:g} s: {(~keep).sum():,}/{len(joint):,} ({(~keep).mean():.2%}); fifth-percentile cutoff includes ties.\n'
          'Cutoff computed across the previously plotted neuron–trial sample. Original UMAP coordinates retained; no retraining or refitting.')
    plot_metadata(filtered,output/'joint_filtered_metadata.png','Joint latents · lowest-spike windows removed',note,
                  'Neuron × trial firing rate',cfg.seed,rate_max=float(joint.firing_rate_hz.max()))
    task=pd.read_csv(directory/'joint_umap_task_coordinates.csv')
    keys=['session','unit_id','source_unit_row','trial_row','stored_trial_index']
    task=task.merge(filtered[keys],on=keys,how='inner',validate='one_to_one',sort=False)
    if len(task)!=len(filtered): raise ValueError('Joint task filter mismatch')
    plot_metadata(task,output/'joint_filtered_task.png','Joint latents · task colors after spike filtering',note,
                  'Population firing rate',cfg.seed,categories=[('outcome','Outcome'),('choice','Choice'),('interaction','Choice × outcome')],
                  rate_field='population_rate_hz',rate_max=float(task.population_rate_hz.max()))
    print('Joint filter:\n'+summary.to_string(index=False),flush=True)


def run(source):
    source=Path(source); cfg=OmegaConf.load(source/'config.yaml')
    output=source/'latent_activity_analysis'; output.mkdir(exist_ok=True)
    neurons,trials,identities,states,spikes=activity_tables(source,cfg)
    trials.to_csv(output/'trial_activity_coordinates.csv',index=False)
    xy=trials[['umap_1','umap_2']].to_numpy()
    fig,axes=plt.subplots(1,3,figsize=(17,5.5))
    numeric_panel(axes[0],xy,trials.population_rate_hz,'Population mean firing rate',log=True)
    numeric_panel(axes[1],xy,trials.active_neurons,'Number of active neurons')
    numeric_panel(axes[2],xy,trials.active_fraction,'Fraction of neurons active',maximum=1.)
    finish(fig,axes,output/'trial_umap_activity.png','Trial latents · observed population activity',
        'Active = at least one observed spike in the −0.5 to +3 s bout-onset window; all retained CP/ACB units, before masking.\nPopulation FR = total spikes / (3.5 s × number of units). Original UMAP coordinates retained; session sizes range from 4 to 161 units.')
    xy=neurons[['umap_1','umap_2']].to_numpy()
    fig,axes=plt.subplots(2,2,figsize=(13,11))
    maximum=max(neurons.reward_rate_hz.max(),neurons.omission_rate_hz.max())
    numeric_panel(axes[0,0],xy,neurons.reward_rate_hz,'Reward-trial firing rate',log=True,maximum=maximum)
    numeric_panel(axes[0,1],xy,neurons.omission_rate_hz,'Omission-trial firing rate',log=True,maximum=maximum)
    numeric_panel(axes[1,0],xy,neurons.rate_change_hz,'Reward − omission firing rate',signed=True)
    region_panel(axes[1,1],xy,neurons)
    finish(fig,axes,output/'neuron_umap_activity.png','Neuron latents · outcome-conditioned firing rate and anatomy',
        'Each rate is the observed mean across that neuron’s reward or omission trials, pooled over choices, in the same 3.5 s bout-onset window.\nReward and omission share a log color scale; difference is signed Hz. Original UMAP coordinates retained; this is not a causal reward-effect estimate.')
    neuron_pca(neurons,identities,output)
    trial_shapes(trials,states,output)
    filter_joint(source,output,spikes,cfg)
    print(f'Completed: {output}',flush=True)
