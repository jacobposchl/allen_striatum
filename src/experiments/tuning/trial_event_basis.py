"""Controlled temporal-resolution experiment on the existing full-model splits."""
import shutil
import numpy as np
import pandas as pd
from scipy import sparse
from joblib import Parallel, delayed
from omegaconf import OmegaConf

from src.common.plotting import STYLE
from src.experiments.tuning.trial_event_glm import temporal_basis, CODING
from src.experiments.tuning.trial_event_covariates import fit_fold
from src.experiments.tuning.trial_event_windows import run as evaluate


def timing(source, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    trials = pd.read_csv(source/'choice_trials.csv')
    data = trials[['id','event_s','cv_subblock','animal_response','rewarded']].copy()
    data['cue_to_first_lick_ms'] = (trials.first_lick_time-trials.goCue_start_time)*1000
    data['cue_to_choice_lick_ms'] = (trials.choice_time-trials.goCue_start_time)*1000
    data['alignment_to_choice_lick_ms'] = (trials.choice_time-trials.event_s)*1000
    data.to_csv(out/'trial_timing.csv',index=False)
    stats = data.filter(like='_ms').describe(percentiles=[.05,.25,.5,.75,.95,.99])
    stats.to_csv(out/'timing_summary.csv')
    with plt.rc_context(STYLE):
        fig,axes = plt.subplots(1,3,figsize=(14,4))
        axes[0].scatter(data.event_s/60,data.cue_to_first_lick_ms,s=9,alpha=.6,color='#2563eb')
        axes[0].set(xlabel='Recording time (min)',ylabel='Cue → first lick (ms)')
        axes[1].hist(data.cue_to_first_lick_ms,bins=np.arange(0,651,10),color='#2563eb')
        axes[1].set(xlabel='Cue → first lick (ms)',ylabel='Trials')
        axes[2].hist(data.alignment_to_choice_lick_ms,bins=20,color='#059669')
        axes[2].set(xlabel='Choice lick − GLM alignment (ms)',ylabel='Trials')
        fig.suptitle('December 10 · cue and lick timing across 526 trials',fontsize=15)
        fig.tight_layout()
        fig.savefig(out/'cue_lick_timing.png',dpi=180)
        plt.close(fig)
    print(stats.to_string(),flush=True)


def compare(old, new):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frames = []
    for bases,path in [(5,old),(31,new)]:
        d = pd.read_csv(path/'trial_window_evaluation/subblock_scores.csv')
        d['basis_count'] = bases
        frames.append(d)
    scores = pd.concat(frames,ignore_index=True)
    summaries=[]
    for metric in ['pearson_r','r_squared']:
        wide = scores.pivot(index=['global_unit_id','subblock','window_ms','evaluation'],columns='basis_count',values=metric).dropna()
        for (block,ms,kind), part in wide.groupby(level=['subblock','window_ms','evaluation']):
            for bases in [5,31]:
                summaries.append(dict(metric=metric,subblock=block,window_ms=ms,evaluation=kind,
                    basis_count=bases,median=part[bases].median(),n_units=len(part),
                    median_paired_change=(part[31]-part[5]).median(),
                    midpoint_min=scores.loc[scores.subblock.eq(block),'midpoint_min'].iloc[0]))
    summary=pd.DataFrame(summaries)
    summary.to_csv(new/'comparison_summary.csv',index=False)
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(2,4,figsize=(18,8),sharex=True,sharey='row')
        for col,(ms,kind) in enumerate([(100,'individual_trials'),(100,'average_response'),(500,'individual_trials'),(500,'average_response')]):
            for row,metric in enumerate(['pearson_r','r_squared']):
                ax=axes[row,col]
                for bases,color in [(5,'#64748b'),(31,'#059669')]:
                    part=summary.loc[summary.window_ms.eq(ms)&summary.evaluation.eq(kind)&summary.metric.eq(metric)&summary.basis_count.eq(bases)].sort_values('subblock')
                    ax.plot(part.midpoint_min,part['median'],'-o',ms=2.5,color=color,label=f'{bases} bases')
                ax.axhline(0,color='#94a3b8',ls='--',lw=.8)
                if row==0: ax.set_title(f'{ms} ms · '+('Individual trials' if kind=='individual_trials' else 'Sub-block average'),fontsize=11)
                else: ax.set_xlabel('Recording time (min)')
                if col==0: ax.set_ylabel('Pearson r' if row==0 else 'R²')
        axes[0,0].legend(frameon=False)
        fig.suptitle('December 10 · finer temporal basis · held-out choice-window prediction',fontsize=16)
        fig.text(.06,.03,'Same full-model inputs, training bins, held-out splits and coefficient prior SD=2. Only the task temporal basis changes.\nEach point: median across neurons matched between models. Scores use −1 to +2 s around choice; negative R² retained.',fontsize=10)
        fig.subplots_adjust(left=.06,right=.99,top=.88,bottom=.15,hspace=.25,wspace=.14)
        fig.savefig(new/'basis_comparison.png',dpi=180)
        plt.close(fig)
    print(summary.groupby(['window_ms','evaluation','metric','basis_count'])['median'].median().to_string(),flush=True)
    original=pd.read_csv(old/'trial_window_evaluation/example_average_curves.csv')
    refined=pd.read_csv(new/'trial_window_evaluation/example_average_curves.csv')
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(3,2,figsize=(11,10))
        for row,unit in enumerate(original.unit_id.unique()):
            for col,ms in enumerate([100,500]):
                a=original.loc[original.unit_id.eq(unit)&original.window_ms.eq(ms)]
                b=refined.loc[refined.unit_id.eq(unit)&refined.window_ms.eq(ms)]
                np.testing.assert_allclose(a.observed_hz,b.observed_hz)
                ax=axes[row,col]
                ax.plot(a.time_from_choice_s,a.observed_hz,'-o',ms=3,color='#334155',label='Observed')
                ax.plot(a.time_from_choice_s,a.predicted_hz,'-o',ms=3,color='#d97706',label='5 bases')
                ax.plot(b.time_from_choice_s,b.predicted_hz,'-o',ms=3,color='#059669',label='31 bases')
                ax.axvline(0,color='#94a3b8',ls=':',lw=.8)
                ax.set(title=f'Unit {unit} · {ms} ms',xlabel='Time from choice (s)',ylabel='Firing rate (Hz)',ylim=(0,None))
        axes[0,0].legend(frameon=False)
        fig.suptitle('December 10 · session-average held-out response',fontsize=16)
        fig.tight_layout(rect=(0,.03,1,.96))
        fig.text(.08,.015,'Same neurons and trials. Session averages do not measure individual-trial prediction.',fontsize=10)
        fig.savefig(new/'average_response_comparison.png',dpi=180)
        plt.close(fig)


def run(comparison):
    source=comparison.parent
    out=comparison/'basis31'
    out.mkdir(exist_ok=True)
    timing(source,out)
    cfg=OmegaConf.load(comparison/'config.yaml')
    cfg.source=str(source)
    cfg.output=str(out)
    cfg.basis_count=31
    if (out/'config.yaml').exists():
        if OmegaConf.to_container(OmegaConf.load(out/'config.yaml')) != OmegaConf.to_container(cfg):
            raise ValueError('Existing experiment settings differ')
    else:
        OmegaConf.save(cfg,out/'config.yaml')
    (out/'cache').mkdir(exist_ok=True)
    (out/'fits').mkdir(exist_ok=True)
    with np.load(source/'design.npz') as saved:
        category,lags=saved['category'],saved['lags_s']
        original=saved['matrix']
    def table(count):
        basis=temporal_basis(lags,-1.,2.,count)
        result=np.zeros((1+4*len(lags),1+4*count))
        result[:,0]=1
        for condition in range(4):
            result[1+condition*len(lags):1+(condition+1)*len(lags),1:]=np.hstack([basis*weight for weight in CODING[condition]])
        return result
    np.testing.assert_allclose(table(5),original,atol=1e-12)
    old=sparse.load_npz(comparison/'cache/task_speed_time.npz')
    new=sparse.hstack([sparse.csr_matrix(table(31)[category]),old[:,21:]],format='csr')
    sparse.save_npz(out/'cache/task_speed_time.npz',new)
    shutil.copyfile(comparison/'cache/grid.npz',out/'cache/grid.npz')
    print(f'Fitting 31 bases: {new.shape[1]} parameters; original model {old.shape[1]}.',flush=True)
    Parallel(n_jobs=3)(delayed(fit_fold)('task_speed_time',fold,cfg,out) for fold in range(3))
    statuses=pd.concat([pd.read_csv(out/'fits'/f'task_speed_time_fold{fold}.csv') for fold in range(3)])
    print(statuses.status.value_counts().to_string(),flush=True)
    if statuses.status.eq('not_converged').any():
        raise RuntimeError('Resolve unconverged fits before comparison')
    evaluate(out,source=source,example_comparison=comparison)
    compare(comparison,out)
