"""Fixed-covariate comparison on the trial-event GLM's original time partitions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from joblib import Parallel, delayed
from omegaconf import OmegaConf

from src.common.plotting import STYLE
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import recording_path, source_fingerprint
from src.experiments.tuning.trial_event_prediction import prediction_scores

MODELS = ['task', 'task_speed', 'task_time', 'task_speed_time']
LABELS = ['Task only', 'Task + speed', 'Task + time', 'Task + speed + time']
COLORS = ['#64748b', '#d97706', '#2563eb', '#059669']


def fit_counts(x, y, exposure, prior_sd, max_iter):
    """Same penalized Poisson likelihood as the event model, on individual time bins."""
    p = x.shape[1]
    if y.sum() <= 0:
        return np.full(p, np.nan), dict(status='no_spikes', converged=False, iterations=0, gradient=np.nan)
    precision = np.r_[0., np.full(p - 1, prior_sd ** -2)]
    scale = max(float(y.sum()), 1.)
    xty = np.asarray(x.T @ y).ravel()
    initial = np.zeros(p); initial[0] = np.log(y.sum() / exposure.sum())
    def objective(beta):
        eta = x @ beta
        if not np.isfinite(eta).all() or eta.max() > 500:
            return np.inf, np.zeros(p)
        mu = exposure * np.exp(eta)
        value = (mu.sum() - xty @ beta + .5 * np.dot(precision, beta ** 2)) / scale
        grad = (np.asarray(x.T @ mu).ravel() - xty + precision * beta) / scale
        return value, grad
    result = minimize(objective, initial, jac=True, method='L-BFGS-B',
        options=dict(maxiter=max_iter, gtol=1e-9, ftol=1e-14, maxls=40, maxcor=20))
    beta = result.x.copy()
    polish_steps = 0
    # L-BFGS may stop on objective precision before the gradient criterion.
    # Newton refinement uses the same convex objective and unchanged penalty.
    for _ in range(5):
        value, grad = objective(beta)
        if np.max(abs(grad)) < 1e-8:
            break
        mu = exposure * np.exp(x @ beta)
        hessian = (x.T @ x.multiply(mu[:, None])).toarray() / scale
        hessian.flat[::p + 1] += precision / scale
        direction = np.linalg.solve(hessian, grad)
        step = 1.
        for _ in range(30):
            candidate = beta - step * direction
            if objective(candidate)[0] <= value - 1e-4 * step * np.dot(grad, direction) + 1e-12:
                beta = candidate
                polish_steps += 1
                break
            step *= .5
        else:
            break
    gradient = float(np.max(abs(objective(beta)[1])))
    converged = gradient < 1e-7
    return beta if converged else np.full(p, np.nan), dict(
        status='fit' if converged else 'not_converged', converged=converged,
        iterations=int(result.nit), polish_steps=polish_steps,
        gradient=gradient, message=str(result.message))


def prepare(cfg, out):
    source = resolve(cfg.source)
    saved_cfg = OmegaConf.load(source / 'config.yaml')
    if float(cfg.coefficient_prior_sd) != float(saved_cfg.coefficient_prior_sd):
        raise ValueError('Keep the original event coefficient prior for this comparison')
    if cfg.speed_transform != 'log1p_cm_s' or cfg.time_knot_spacing_s <= 0:
        raise ValueError('Use log1p_cm_s and positive time-knot spacing')
    with np.load(source / 'design.npz') as d:
        data = {k: d[k] for k in ['matrix', 'category', 'edges_s', 'centers_s', 'valid',
                                 'group', 'cv_train_valid', 'cv_fold_for_group', 'cv_fold_for_bin']}
    for fold in range(3):
        if np.any(data['cv_train_valid'][fold] & (data['cv_fold_for_bin'] == fold)):
            raise ValueError('Training and held-out bins overlap')
    with Recording(recording_path(saved_cfg)) as r:
        timestamps, values = r.signal('speed', domain='behavior')
        timestamps = timestamps - r.info['origin_s']
        values = np.abs(np.asarray(values).reshape(-1))
        if not np.isfinite(values).all() or np.max(np.diff(timestamps)) > .02:
            raise ValueError('Speed has missing samples; a matched-bin policy is required')
        centers = data['centers_s']
        needed = data['valid'] | data['cv_train_valid'].any(axis=0)
        if centers[needed].min() < timestamps[0] - .01 or centers[needed].max() > timestamps[-1] + .01:
            raise ValueError('Speed does not cover the analyzed time bins')
        speed = np.interp(centers, timestamps, values)
    start, stop = data['edges_s'][[0, -1]]
    internal = np.arange(start + cfg.time_knot_spacing_s, stop, cfg.time_knot_spacing_s)
    knots = np.r_[np.repeat(start, 4), internal, np.repeat(stop, 4)]
    time = sparse.csr_matrix(BSpline.design_matrix(centers, knots, 3))[:, 1:]
    task = sparse.csr_matrix(data['matrix'][data['category']])
    speed_design = sparse.csr_matrix(np.log1p(speed)[:, None])
    matrices = dict(task=task, task_speed=sparse.hstack([task, speed_design], format='csr'),
                    task_time=sparse.hstack([task, time], format='csr'),
                    task_speed_time=sparse.hstack([task, speed_design, time], format='csr'))
    cache = out / 'cache'; cache.mkdir(parents=True, exist_ok=True)
    for name, matrix in matrices.items(): sparse.save_npz(cache / f'{name}.npz', matrix)
    np.savez_compressed(cache / 'grid.npz', widths=np.diff(data['edges_s']), valid=data['valid'],
        group=data['group'], train=data['cv_train_valid'], fold=data['cv_fold_for_bin'],
        full_width=np.isclose(np.diff(data['edges_s']), saved_cfg.bin_size_s, atol=1e-8, rtol=0),
        speed_cm_s=speed, time_knots_s=knots)
    return dict(source_fingerprint=source_fingerprint(recording_path(saved_cfg)),
        training_masks_sha256=hashlib.sha256(data['cv_train_valid'].tobytes()).hexdigest(),
        design_columns={k: v.shape[1] for k, v in matrices.items()},
        speed='log(1 + absolute speed in cm/s), linearly interpolated onto bin centers; at most 10-ms endpoint extension',
        time='Cubic B-splines, fixed 600-second internal-knot spacing, first column omitted alongside intercept',
        likelihood='Poisson counts with exact bin-duration exposure; same fixed Gaussian coefficient prior SD=2; unpenalized intercept',
        evaluation='Original valid full-width 20-ms bins, all task time, no spike smoothing. Per-subblock r and 1-SSE/SST. Matched units across all four models.',
        original_model='Reused original held-out coefficients; validated against direct fine-bin solver',
        splits='Original three held-out folds and one-second training guards, unchanged; no held-out tuning')


def fit_fold(model, fold, cfg, out):
    source = resolve(cfg.source)
    x = sparse.load_npz(out / 'cache' / f'{model}.npz')
    with np.load(out / 'cache/grid.npz') as d:
        mask = d['train'][fold]; exposure = d['widths'][mask]
    x = x[mask]
    counts = np.load(source / 'fine_counts.npy', mmap_mode='r')
    target = out / 'fits' / f'{model}_fold{fold}.npz'
    if target.exists() and target.with_suffix('.csv').exists():
        with np.load(target) as saved:
            coefficients = list(saved['coefficients'])
        audit = pd.read_csv(target.with_suffix('.csv')).to_dict(orient='records')
        pending = [i for i, row in enumerate(audit) if row['status'] == 'not_converged']
        if not pending:
            print(f'Reusing {model} fold {fold}', flush=True); return
        print(f'Refining {len(pending)} fits for {model} fold {fold}', flush=True)
    else:
        coefficients, audit = [None] * len(counts), [None] * len(counts)
        pending = range(len(counts))
    for i in pending:
        beta, status = fit_counts(x, counts[i, mask].astype(float), exposure,
                                  float(cfg.coefficient_prior_sd), int(cfg.max_iter))
        coefficients[i] = beta
        audit[i] = dict(unit_row=i, model=model, fold=fold, **status)
        if (i + 1) % 80 == 0:
            print(f'{model} fold {fold}: {i+1}/{len(counts)}', flush=True)
    temporary = target.with_suffix('.partial.npz')
    np.savez_compressed(temporary, coefficients=np.asarray(coefficients)); temporary.replace(target)
    pd.DataFrame(audit).to_csv(target.with_suffix('.csv'), index=False)
    print(f'Completed {model} fold {fold}', flush=True)


def evaluate(cfg, out):
    source = resolve(cfg.source)
    units = pd.read_csv(source / 'units.csv'); audit = pd.read_csv(source / 'subblock_audit.csv')
    counts = np.load(source / 'fine_counts.npy', mmap_mode='r')
    with np.load(out / 'cache/grid.npz') as d:
        grid = {k:d[k] for k in ['widths', 'valid', 'group', 'fold', 'full_width']}
    rows = []
    for model in MODELS:
        x = sparse.load_npz(out / 'cache' / f'{model}.npz')
        if model == 'task':
            with np.load(source / 'profiles.npz') as saved:
                if not np.array_equal(saved['global_unit_id'], units.global_unit_id.to_numpy(str)):
                    raise ValueError('Unit ordering mismatch')
                coefs = saved['cv_coefficients']
        else:
            coefs = np.stack([np.load(out / 'fits' / f'{model}_fold{f}.npz')['coefficients'] for f in range(3)], axis=1)
        for block in audit.itertuples(index=False):
            select = grid['valid'] & grid['full_width'] & (grid['group'] == block.subblock)
            assert np.all(grid['fold'][select] == block.fold)
            part = x[select]; widths = grid['widths'][select]
            beta = coefs[:, block.fold]
            predicted = np.exp(part @ beta.T) * widths[:, None]
            for i, unit in units.iterrows():
                y = np.asarray(counts[i, select], float)
                r, r2 = prediction_scores(y, predicted[:, i])
                rows.append(dict(model=model, global_unit_id=unit.global_unit_id, unit_id=unit.id,
                    subblock=block.subblock, fold=block.fold, start_s=block.start_s, stop_s=block.stop_s,
                    midpoint_min=(block.start_s + block.stop_s)/120,
                    n_bins=int(select.sum()), pearson_r=r, r_squared=r2))
    scores = pd.DataFrame(rows)
    scores.to_csv(out / 'prediction_scores.csv', index=False)
    summaries=[]
    for metric in ['pearson_r', 'r_squared']:
        wide=scores.pivot(index=['global_unit_id','subblock'], columns='model', values=metric)
        matched=wide.dropna()
        for block, part in matched.groupby(level='subblock'):
            for model in MODELS:
                values=part[model]
                summaries.append(dict(metric=metric, subblock=block, model=model, n_units=len(values),
                    midpoint_min=scores.loc[scores.subblock.eq(block),'midpoint_min'].iloc[0],
                    median=values.median(),q25=values.quantile(.25),q75=values.quantile(.75),
                    median_change_vs_task=(values-part['task']).median()))
    summary=pd.DataFrame(summaries); summary.to_csv(out/'timecourse_summary.csv',index=False)
    plot(summary,audit,out)
    return scores,summary


def plot(summary,audit,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context(STYLE):
        fig, axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
        for ax,metric,label in zip(axes,['pearson_r','r_squared'],['Pearson r','R²']):
            for model,name,color in zip(MODELS,LABELS,COLORS):
                part=summary.loc[summary.metric.eq(metric)&summary.model.eq(model)].sort_values('subblock')
                ax.plot(part.midpoint_min,part['median'],'-o',color=color,label=name,lw=1.8,ms=3)
            for boundary in audit.loc[audit.fold.eq(0),'start_s'].iloc[1:]:
                ax.axvline(boundary/60,color='#b8c1cc',lw=.7,ls=':')
            ax.axhline(0,color='#64748b',lw=.8,ls='--');ax.set_ylabel(label);ax.grid(axis='y',alpha=.15)
        axes[0].legend(ncol=2,fontsize=9)
        axes[1].set(xlabel='Recording time (minutes)',xlim=(audit.start_s.iloc[0]/60,audit.stop_s.iloc[-1]/60))
        fig.suptitle('December 10 · held-out spike prediction',fontsize=15,x=.09,ha='left')
        fig.text(.09,.91,'Same folds and 20-ms test bins · population medians across matched neurons',fontsize=10)
        fig.text(.09,.035,'Speed: log(1 + cm/s). Time: cubic spline, knots every 10 min. Fixed coefficient prior; no held-out tuning.\n'
            'Each point: one held-out sub-block. Dotted lines: nine trial blocks. Negative R² retained.',fontsize=9,color='#526071')
        fig.subplots_adjust(left=.09,right=.98,top=.85,bottom=.15,hspace=.2)
        fig.savefig(out/'prediction_comparison.png',dpi=190);plt.close(fig)


def run(cfg):
    out=resolve(cfg.output);out.mkdir(parents=True,exist_ok=True)
    config_path=out/'config.yaml'
    if config_path.exists():
        if OmegaConf.to_container(OmegaConf.load(config_path))!=OmegaConf.to_container(cfg):
            raise ValueError('Comparison settings differ; choose a new output directory')
    else: OmegaConf.save(cfg,config_path)
    method=prepare(cfg,out)
    (out/'method.json').write_text(json.dumps(method,indent=2)+'\n')
    (out/'fits').mkdir(exist_ok=True)
    Parallel(n_jobs=int(cfg.workers))(
        delayed(fit_fold)(model,fold,cfg,out) for model in MODELS[1:] for fold in range(3))
    scores,summary=evaluate(cfg,out)
    print(summary.groupby(['metric','model'])['median'].agg(['min','median','max']).to_string(),flush=True)
    print(f'Completed {out}',flush=True)
