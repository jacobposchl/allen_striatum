"""Observed versus expected one-second counts and held-out error diagnostics."""
import numpy as np
import pandas as pd
from scipy import sparse

from src.common.plotting import STYLE
from src.experiments.tuning.trial_event_prediction import prediction_scores
from src.experiments.tuning.trial_event_timescales import window_indices


def run(comparison):
    source = comparison.parent
    out = comparison/'individual_predictions'
    out.mkdir(exist_ok=True)
    scores = pd.read_csv(comparison/'timescale_comparison/prediction_scores.csv')
    scores = scores.loc[scores.model.eq('task_speed_time') & scores.window_ms.eq(1000)]
    ranking = scores.groupby('global_unit_id').r_squared.agg(['median', 'count'])
    ranking = ranking.loc[ranking['count'].eq(27)].sort_values('median')
    positions = [round(q*(len(ranking)-1)) for q in [.1, .5, .9]]
    ids = ranking.iloc[positions].index.tolist()
    units = pd.read_csv(source/'units.csv')
    unit_rows = [int(np.flatnonzero(units.global_unit_id.eq(uid))[0]) for uid in ids]
    audit = pd.read_csv(source/'subblock_audit.csv')
    counts = np.load(source/'fine_counts.npy', mmap_mode='r')
    with np.load(source/'design.npz') as saved:
        edges = saved['edges_s']
    with np.load(comparison/'cache/grid.npz') as saved:
        grid = {k:saved[k] for k in ['valid','full_width','group','fold','widths']}
    design = sparse.load_npz(comparison/'cache/task_speed_time.npz')
    coefficients = []
    for fold in range(3):
        with np.load(comparison/'fits'/f'task_speed_time_fold{fold}.npz') as saved:
            coefficients.append(saved['coefficients'][unit_rows])
    series, diagnostics = [], []
    for block in audit.itertuples(index=False):
        selected = np.flatnonzero(grid['valid'] & grid['full_width'] & (grid['group']==block.subblock))
        assert np.all(grid['fold'][selected] == block.fold)
        windows = window_indices(selected, 50)
        duration = grid['widths'][selected][windows].sum(axis=1)
        np.testing.assert_allclose(duration, 1., atol=1e-8)
        observed = np.asarray(counts[unit_rows][:, selected], float).T[windows].sum(axis=1)/duration[:,None]
        expected = (np.exp(design[selected] @ coefficients[block.fold].T)*grid['widths'][selected,None])[windows].sum(axis=1)/duration[:,None]
        time = (edges[selected[windows[:,0]]] + edges[selected[windows[:,-1]]+1])/120
        for i, uid in enumerate(ids):
            y, mu = observed[:,i], expected[:,i]
            r, r2 = prediction_scores(y, mu)
            reference = scores.loc[scores.global_unit_id.eq(uid) & scores.subblock.eq(block.subblock)].iloc[0]
            np.testing.assert_allclose([r,r2], [reference.pearson_r,reference.r_squared], atol=1e-9)
            variance = y.var()
            bias = (mu.mean()-y.mean())**2/variance
            amplitude = (mu.std()-y.std())**2/variance
            timing = 2*(y.std()*mu.std()-np.mean((y-y.mean())*(mu-mu.mean())))/variance
            np.testing.assert_allclose(bias+amplitude+timing, 1-r2, atol=1e-10)
            diagnostics.append(dict(global_unit_id=uid, unit_id=units.iloc[unit_rows[i]].id,
                region=units.iloc[unit_rows[i]].brain_region, subblock=block.subblock,
                pearson_r=r, r_squared=r2, observed_mean_hz=y.mean(), predicted_mean_hz=mu.mean(),
                observed_sd_hz=y.std(), predicted_sd_hz=mu.std(),
                normalized_bias_error=bias, normalized_amplitude_error=amplitude,
                normalized_covariation_error=timing))
            series.append(pd.DataFrame(dict(global_unit_id=uid, subblock=block.subblock,
                time_min=time, observed_hz=y, predicted_hz=mu)))
    series = pd.concat(series, ignore_index=True)
    diagnostics = pd.DataFrame(diagnostics)
    diagnostics.to_csv(out/'subblock_diagnostics.csv',index=False)
    series.to_csv(out/'heldout_rates.csv',index=False)
    selected_units = units.iloc[unit_rows][['global_unit_id','id','brain_region','label']].copy()
    selected_units['selection_percentile'] = [10,50,90]
    selected_units['median_subblock_r_squared'] = ranking.loc[ids,'median'].to_numpy()
    selected_units.to_csv(out/'selected_units.csv',index=False)
    plot(series, diagnostics, selected_units, audit, out)
    print(selected_units.to_string(index=False))
    print(diagnostics.groupby('unit_id').median(numeric_only=True).to_string())


def plot(series, diagnostics, units, audit, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3,3,figsize=(18,11),gridspec_kw={'width_ratios':[2.2,1.6,1]})
        for row, unit in enumerate(units.itertuples(index=False)):
            data = series.loc[series.global_unit_id.eq(unit.global_unit_id)]
            diag = diagnostics.loc[diagnostics.global_unit_id.eq(unit.global_unit_id)]
            typical = diag.iloc[np.argmin(abs(diag.r_squared-diag.r_squared.median()))]
            subblock = int(typical.subblock)
            zoom = data.loc[data.subblock.eq(subblock)]
            for column, part in enumerate([data,zoom]):
                ax = axes[row,column]
                # Separate lines at discarded intervals and held-out boundaries.
                breaks = np.r_[0,np.flatnonzero((np.diff(part.time_min)*60>1.00001) | (np.diff(part.subblock)!=0))+1,len(part)]
                for a,b in zip(breaks[:-1],breaks[1:]):
                    p = part.iloc[a:b]
                    ax.plot(p.time_min,p.observed_hz,color='#64748b',lw=.7,alpha=.75)
                    ax.plot(p.time_min,p.predicted_hz,color='#059669',lw=1.2)
                ax.set_ylim(bottom=0)
                ax.set_xlabel('Recording time (min)')
                ax.set_ylabel('Firing rate (Hz)')
                ax.grid(axis='y',alpha=.15)
            axes[row,0].set_title(f'Unit {unit.id} · {unit.brain_region} · {unit.label}\n{unit.selection_percentile}th percentile: median sub-block R² = {unit.median_subblock_r_squared:.3f}',loc='left',fontsize=11)
            for boundary in audit.start_s.iloc[1:]:
                axes[row,0].axvline(boundary/60,color='#b8c1cc',lw=.5,ls=':',alpha=.6)
            axes[row,0].axvspan(zoom.time_min.min(),zoom.time_min.max(),color='#eab308',alpha=.15)
            axes[row,1].set_title(f'Typical sub-block {subblock+1} · r = {typical.pearson_r:.2f}, R² = {typical.r_squared:.3f}',fontsize=11)
            ax = axes[row,2]
            ax.scatter(zoom.observed_hz,zoom.predicted_hz,s=12,alpha=.4,color='#059669',edgecolors='none')
            limit = max(zoom.observed_hz.max(),zoom.predicted_hz.max())*1.05
            ax.plot([0,limit],[0,limit],'--',color='#64748b',lw=1)
            ax.set(xlim=(0,limit),ylim=(0,limit),xlabel='Observed (Hz)',ylabel='Predicted (Hz)',aspect='equal')
            ax.set_title(f'Means: {typical.observed_mean_hz:.2f} / {typical.predicted_mean_hz:.2f} Hz\nSDs: {typical.observed_sd_hz:.2f} / {typical.predicted_sd_hz:.2f} Hz',fontsize=10)
        from matplotlib.lines import Line2D
        fig.legend([Line2D([],[],color='#64748b'),Line2D([],[],color='#059669')],['Observed, 1-second bins','Full model, held out'],loc='upper center',bbox_to_anchor=(.5,.956),ncol=2,frameon=False)
        fig.suptitle('December 10 · individual observed versus predicted firing rates',fontsize=17,y=.99)
        fig.text(.06,.025,'Neurons selected at the 10th, 50th and 90th percentiles of median sub-block R² among neurons with all 27 scores.\nYellow: zoomed sub-block, chosen nearest each neuron’s median R². Scatter uses that same sub-block; dashed line is equality. No refitting or extra smoothing.',fontsize=10,color='#526071')
        fig.subplots_adjust(left=.06,right=.98,bottom=.11,top=.88,wspace=.25,hspace=.57)
        fig.savefig(out/'individual_predictions_1s.png',dpi=170)
        plt.close(fig)
