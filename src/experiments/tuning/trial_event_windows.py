"""Choice-aligned evaluation of existing out-of-fold full-model predictions."""
import hashlib
import numpy as np
import pandas as pd
from scipy import sparse

from src.common.plotting import STYLE
from src.experiments.tuning.trial_event_prediction import prediction_scores


def run(comparison, source=None, example_comparison=None):
    source = comparison.parent if source is None else source
    out = comparison/'trial_window_evaluation'
    out.mkdir(exist_ok=True)
    units = pd.read_csv(source/'units.csv')
    trials = pd.read_csv(source/'choice_trials.csv')
    audit = pd.read_csv(source/'subblock_audit.csv')
    counts = np.load(source/'fine_counts.npy', mmap_mode='r')
    with np.load(source/'design.npz') as saved:
        edges, valid, groups, folds = [saved[k] for k in ['edges_s','valid','group','cv_fold_for_bin']]
    design = sparse.load_npz(comparison/'cache/task_speed_time.npz')
    paths = [comparison/'fits'/f'task_speed_time_fold{f}.npz' for f in range(3)]
    hashes = [hashlib.sha256(p.read_bytes()).digest() for p in paths]
    coefficients = []
    for path in paths:
        with np.load(path) as saved:
            coefficients.append(saved['coefficients'])
    observed, predicted, retained, exclusions = [], [], [], []
    for trial in trials.itertuples(index=False):
        target = trial.event_s + np.linspace(-1,2,31)
        right = np.clip(np.searchsorted(edges,target),0,len(edges)-1)
        left = np.maximum(right-1,0)
        indices = np.where(abs(edges[left]-target)<abs(edges[right]-target),left,right)
        reason = ''
        if not np.allclose(edges[indices],target,atol=1e-8,rtol=0):
            reason = 'incomplete_window'
        elif not valid[indices[0]:indices[-1]].all():
            reason = 'invalid_data'
        elif not np.all(groups[indices[0]:indices[-1]] == trial.cv_subblock):
            reason = 'crosses_heldout_subblock'
        if reason:
            exclusions.append(dict(trial_id=trial.id,reason=reason))
            continue
        selection = np.arange(indices[0],indices[-1])
        assert np.all(folds[selection] == trial.cv_fold)
        durations = np.diff(edges)[selection]
        y = np.asarray(counts[:,selection],float).T
        mu = np.exp(design[selection] @ coefficients[trial.cv_fold].T)*durations[:,None]
        starts = indices[:-1]-indices[0]
        observed.append(np.add.reduceat(y,starts,axis=0))
        predicted.append(np.add.reduceat(mu,starts,axis=0))
        np.testing.assert_allclose(np.add.reduceat(durations,starts),.1,atol=1e-8)
        np.testing.assert_allclose(observed[-1].sum(axis=0), y.sum(axis=0))
        np.testing.assert_allclose(predicted[-1].sum(axis=0), mu.sum(axis=0),equal_nan=True)
        retained.append(dict(trial_id=trial.id,subblock=trial.cv_subblock,fold=trial.cv_fold,
            event_s=trial.event_s,condition=trial.condition))
    metadata = pd.DataFrame(retained)
    metadata.to_csv(out/'included_trials.csv',index=False)
    pd.DataFrame(exclusions,columns=['trial_id','reason']).to_csv(out/'excluded_trials.csv',index=False)
    observed, predicted = np.stack(observed), np.stack(predicted)
    rows, individual, average = [], [], []
    for ms, factor in [(100,1),(500,5)]:
        y = observed.reshape(len(metadata),30//factor,factor,len(units)).sum(axis=2)/(ms/1000)
        mu = predicted.reshape(len(metadata),30//factor,factor,len(units)).sum(axis=2)/(ms/1000)
        for block in audit.itertuples(index=False):
            select = metadata.subblock.eq(block.subblock).to_numpy()
            for i, uid in enumerate(units.global_unit_id):
                for kind, a, b in [('individual_trials',y[select,:,i].ravel(),mu[select,:,i].ravel()),
                                   ('average_response',y[select,:,i].mean(axis=0),mu[select,:,i].mean(axis=0))]:
                    r,r2 = prediction_scores(a,b)
                    rows.append(dict(global_unit_id=uid,subblock=block.subblock,window_ms=ms,
                        evaluation=kind,n_trials=int(select.sum()),midpoint_min=(block.start_s+block.stop_s)/120,
                        pearson_r=r,r_squared=r2))
        for i,uid in enumerate(units.global_unit_id):
            for t, trial in enumerate(metadata.itertuples(index=False)):
                r,r2 = prediction_scores(y[t,:,i],mu[t,:,i])
                individual.append(dict(global_unit_id=uid,trial_id=trial.trial_id,window_ms=ms,pearson_r=r,r_squared=r2))
            # Session-average profiles, with every trial predicted out of fold.
            for condition in [-1,0,1,2,3]:
                select = np.ones(len(metadata),bool) if condition == -1 else metadata.condition.eq(condition).to_numpy()
                a,b = y[select,:,i].mean(axis=0),mu[select,:,i].mean(axis=0)
                r,r2 = prediction_scores(a,b)
                average.append(dict(global_unit_id=uid,window_ms=ms,condition=condition,n_trials=int(select.sum()),pearson_r=r,r_squared=r2))
    scores = pd.DataFrame(rows)
    scores.to_csv(out/'subblock_scores.csv',index=False)
    pd.DataFrame(individual).to_csv(out/'individual_trial_scores.csv',index=False)
    pd.DataFrame(average).to_csv(out/'session_average_scores.csv',index=False)
    summaries = []
    for metric in ['pearson_r','r_squared']:
        wide = scores.pivot(index=['global_unit_id','subblock'],columns=['window_ms','evaluation'],values=metric).dropna()
        for block, part in wide.groupby(level='subblock'):
            for (ms,kind) in wide.columns:
                summaries.append(dict(subblock=block,window_ms=ms,evaluation=kind,metric=metric,
                    median=part[(ms,kind)].median(),n_units=len(part),
                    midpoint_min=scores.loc[scores.subblock.eq(block),'midpoint_min'].iloc[0]))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out/'timecourse_summary.csv',index=False)
    plot_summary(summary,out)
    plot_examples(observed,predicted,metadata,units,comparison if example_comparison is None else example_comparison,out)
    assert hashes == [hashlib.sha256(p.read_bytes()).digest() for p in paths]
    print(f'Included {len(metadata)}/{len(trials)} trials. Exclusions: {exclusions}')
    print(summary.groupby(['window_ms','evaluation','metric'])['median'].median().to_string())
    print('Saved coefficients unchanged. Exact count aggregation and exposure checks passed.')


def plot_summary(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2,2,figsize=(12,8),sharex=True,sharey='row')
        for col,ms in enumerate([100,500]):
            for row,metric in enumerate(['pearson_r','r_squared']):
                ax = axes[row,col]
                for kind,label,color in [('individual_trials','Individual trials (unaveraged bins)','#64748b'),('average_response','Average response within sub-block','#059669')]:
                    part = summary.loc[summary.window_ms.eq(ms)&summary.metric.eq(metric)&summary.evaluation.eq(kind)].sort_values('subblock')
                    ax.plot(part.midpoint_min,part['median'],'-o',ms=3,color=color,label=label)
                ax.axhline(0,color='#94a3b8',ls='--',lw=.8)
                ax.grid(axis='y',alpha=.15)
                if row==0: ax.set_title(f'{ms} ms')
                else: ax.set_xlabel('Recording time (min)')
                if col==0: ax.set_ylabel('Pearson r' if row==0 else 'R²')
        handles,labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.93),ncol=2,frameon=False)
        fig.suptitle('December 10 · full-model prediction within choice windows',fontsize=16,y=.98)
        fig.text(.08,.035,'−1 to +2 s around choice · original held-out predictions, no refitting\nEach point: median across matched neurons. Average-response scores use 30 time bins at 100 ms, only 6 at 500 ms.',fontsize=10)
        fig.subplots_adjust(left=.08,right=.98,top=.83,bottom=.14,hspace=.2)
        fig.savefig(out/'trial_window_accuracy.png',dpi=170)
        plt.close(fig)


def plot_examples(observed,predicted,metadata,units,comparison,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    examples = pd.read_csv(comparison/'individual_predictions/selected_units.csv')
    curves = []
    with plt.rc_context(STYLE):
        fig,axes = plt.subplots(3,6,figsize=(22,11),gridspec_kw={'width_ratios':[1,1,1.35,1,1,1.35]})
        fig.subplots_adjust(left=.05,right=.99,top=.91,bottom=.12,hspace=.8,wspace=.45)
        for row,unit in enumerate(examples.itertuples(index=False)):
            i = int(np.flatnonzero(units.global_unit_id.eq(unit.global_unit_id))[0])
            for scale,(ms,factor) in enumerate([(100,1),(500,5)]):
                y = observed[:,:,i].reshape(len(metadata),30//factor,factor).sum(axis=2)/(ms/1000)
                mu = predicted[:,:,i].reshape(len(metadata),30//factor,factor).sum(axis=2)/(ms/1000)
                limit = max(y.max(),mu.max())
                for offset,data,title in [(0,y,'Observed'),(1,mu,'Predicted')]:
                    ax = axes[row,scale*3+offset]
                    im = ax.imshow(data,aspect='auto',origin='upper',extent=(-1,2,len(metadata)+.5,.5),vmin=0,vmax=limit,cmap='magma',interpolation='nearest')
                    ax.axvline(0,color='white',ls=':',lw=.7)
                    ax.set_title(f'{title} · {ms} ms',fontsize=11)
                    ax.set_xlabel('From choice (s)')
                    if offset==0: ax.set_ylabel(f'Unit {unit.id} · {unit.brain_region} · {unit.label}\nTrial (chronological)')
                    else: ax.set_yticks([])
                fig.colorbar(im,ax=list(axes[row,scale*3:scale*3+2]),orientation='horizontal',fraction=.045,pad=.15,label='Hz (shared observed/predicted scale)')
                ax = axes[row,scale*3+2]
                times = np.linspace(-1,2,y.shape[1],endpoint=False)+(ms/2000)
                a,b = y.mean(axis=0),mu.mean(axis=0)
                curves.extend(dict(unit_id=unit.id,window_ms=ms,time_from_choice_s=t,
                    observed_hz=actual,predicted_hz=expected)
                    for t,actual,expected in zip(times,a,b))
                r,r2 = prediction_scores(a,b)
                ax.plot(times,a,'-o',ms=3,color='#64748b',label='Observed')
                ax.plot(times,b,'-o',ms=3,color='#059669',label='Predicted')
                ax.axvline(0,color='#94a3b8',ls=':',lw=.8)
                ax.set_title(f'Average · {ms} ms\nr = {r:.2f}, R² = {r2:.2f}',fontsize=11)
                ax.set(xlabel='From choice (s)',ylabel='Firing rate (Hz)',ylim=(0,None))
                if row==0 and scale==0: ax.legend(fontsize=8,frameon=False)
        fig.suptitle(f'December 10 · {len(metadata)} held-out choice windows · same three example neurons',fontsize=17,y=.99)
        fig.text(.05,.025,'Each heatmap row is one trial; observed and predicted panels share the full color range within each pair. No smoothing.\nAverage curves pool held-out trials across the session and conditions; they do not measure individual-trial accuracy. All predictions use the original held-out fold.',fontsize=10)
        fig.savefig(out/'trial_window_examples.png',dpi=180)
        plt.close(fig)
    pd.DataFrame(curves).to_csv(out/'example_average_curves.csv',index=False)
