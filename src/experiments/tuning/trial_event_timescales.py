"""Rebin existing out-of-fold counts without fitting or crossing data gaps."""
import hashlib

import numpy as np
import pandas as pd
from scipy import sparse

from src.common.plotting import STYLE
from src.experiments.tuning.trial_event_covariates import MODELS, LABELS, COLORS
from src.experiments.tuning.trial_event_prediction import prediction_scores

SCALES = [1, 5, 25, 50]


def window_indices(selected, size):
    """Indices into selected bins, grouped only within consecutive original bins."""
    boundaries = np.r_[0, np.flatnonzero(np.diff(selected) != 1) + 1, len(selected)]
    chunks = [np.arange(a, a + (b-a)//size*size).reshape(-1, size)
              for a, b in zip(boundaries[:-1], boundaries[1:])]
    return np.concatenate(chunks, axis=0)


def run(comparison):
    source = comparison.parent
    out = comparison / 'timescale_comparison'
    out.mkdir(exist_ok=True)
    fit_paths = [source/'profiles.npz', *sorted((comparison/'fits').glob('*.npz'))]
    fingerprints = [hashlib.sha256(p.read_bytes()).digest() for p in fit_paths]
    units = pd.read_csv(source/'units.csv')
    audit = pd.read_csv(source/'subblock_audit.csv')
    counts = np.load(source/'fine_counts.npy', mmap_mode='r')
    with np.load(comparison/'cache/grid.npz') as saved:
        grid = {k: saved[k] for k in ['valid', 'full_width', 'group', 'fold', 'widths']}
    if not np.allclose(grid['widths'][grid['full_width']], .02, atol=1e-8, rtol=0):
        raise ValueError('Expected native 20-ms bins')
    rows, coverage = [], []
    for model in MODELS:
        design = sparse.load_npz(comparison/'cache'/f'{model}.npz')
        if model == 'task':
            with np.load(source/'profiles.npz') as saved:
                assert np.array_equal(saved['global_unit_id'], units.global_unit_id.to_numpy(str))
                coefficients = saved['cv_coefficients']
        else:
            coefficients = []
            for fold in range(3):
                with np.load(comparison/'fits'/f'{model}_fold{fold}.npz') as saved:
                    coefficients.append(saved['coefficients'])
            coefficients = np.stack(coefficients, axis=1)
        for block in audit.itertuples(index=False):
            selected = np.flatnonzero(grid['valid'] & grid['full_width'] & (grid['group']==block.subblock))
            assert np.all(grid['fold'][selected] == block.fold)
            observed = np.asarray(counts[:, selected], dtype=float).T
            predicted = np.exp(design[selected] @ coefficients[:, block.fold].T) * grid['widths'][selected, None]
            for size in SCALES:
                windows = window_indices(selected, size)
                if size > 1:
                    assert np.all(np.diff(selected[windows], axis=1) == 1)
                y = observed[windows].sum(axis=1)
                mu = predicted[windows].sum(axis=1)
                if model == MODELS[0]:
                    coverage.append(dict(subblock=block.subblock, window_ms=size*20,
                        n_windows=len(windows), retained_s=len(windows)*size*.02,
                        eligible_20ms_s=len(selected)*.02,
                        retained_fraction=len(windows)*size/len(selected)))
                for i, unit in enumerate(units.itertuples(index=False)):
                    r, r2 = prediction_scores(y[:, i], mu[:, i])
                    rows.append(dict(model=model, global_unit_id=unit.global_unit_id,
                        subblock=block.subblock, fold=block.fold, window_ms=size*20,
                        midpoint_min=(block.start_s+block.stop_s)/120,
                        n_windows=len(windows), pearson_r=r, r_squared=r2))
        print(f'Evaluated saved predictions: {model}', flush=True)
    scores = pd.DataFrame(rows)
    old = pd.read_csv(comparison/'prediction_scores.csv')
    keys = ['model', 'global_unit_id', 'subblock']
    check = scores.loc[scores.window_ms.eq(20)].merge(old, on=keys, suffixes=('_new','_old'), validate='one_to_one')
    assert len(check) == len(old)
    for metric in ['pearson_r', 'r_squared']:
        np.testing.assert_allclose(check[metric+'_new'], check[metric+'_old'], atol=1e-10, rtol=1e-9, equal_nan=True)
    summaries = []
    for metric in ['pearson_r', 'r_squared']:
        # Hold the neuron population fixed across all four models AND timescales.
        wide = scores.pivot(index=['global_unit_id','subblock'], columns=['window_ms','model'], values=metric).dropna()
        for block, part in wide.groupby(level='subblock'):
            midpoint = scores.loc[scores.subblock.eq(block),'midpoint_min'].iloc[0]
            for size in SCALES:
                for model in MODELS:
                    values = part[(size*20, model)]
                    summaries.append(dict(metric=metric, subblock=block, window_ms=size*20,
                        model=model, midpoint_min=midpoint, n_units=len(values), median=values.median()))
    summary = pd.DataFrame(summaries)
    scores.to_csv(out/'prediction_scores.csv', index=False)
    summary.to_csv(out/'timecourse_summary.csv', index=False)
    pd.DataFrame(coverage).to_csv(out/'coverage.csv', index=False)
    overall = summary.groupby(['window_ms','model','metric'])['median'].median().unstack('metric')
    overall.to_csv(out/'model_summary.csv')
    plot(summary, audit, out)
    assert fingerprints == [hashlib.sha256(p.read_bytes()).digest() for p in fit_paths]
    print('20-ms scores reproduce previous results; all saved fit files unchanged.')
    print(overall.to_string())
    print(pd.DataFrame(coverage).groupby('window_ms')[['retained_s','eligible_20ms_s']].sum().to_string())


def plot(summary, audit, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharex=True, sharey='row')
        for column, size in enumerate(SCALES):
            for row, metric in enumerate(['pearson_r', 'r_squared']):
                ax = axes[row, column]
                for model, label, color in zip(MODELS, LABELS, COLORS):
                    part = summary.loc[summary.window_ms.eq(size*20) & summary.metric.eq(metric) & summary.model.eq(model)].sort_values('subblock')
                    ax.plot(part.midpoint_min, part['median'], '-o', ms=2.5, lw=1.7, color=color, label=label)
                for boundary in audit.loc[audit.fold.eq(0), 'start_s'].iloc[1:]:
                    ax.axvline(boundary/60, color='#b8c1cc', lw=.7, ls=':')
                ax.axhline(0, color='#64748b', lw=.8, ls='--')
                ax.grid(axis='y', alpha=.15)
                ax.set_xlim(audit.start_s.iloc[0]/60, audit.stop_s.iloc[-1]/60)
                if row == 0:
                    ax.set_title(f'{size*20} ms' if size < 50 else '1 second')
                else:
                    ax.set_xlabel('Recording time (min)')
        axes[0,0].set_ylabel('Pearson r')
        axes[1,0].set_ylabel('R²')
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.52,.94), ncol=4, frameon=False)
        fig.suptitle('December 10 · held-out prediction at four timescales', fontsize=17, y=.99)
        fig.text(.065,.035,'Each point: median across the same eligible neurons across models and timescales within a held-out sub-block. Shared y-axis ranges.\n'
            'Observed and expected counts summed without refitting. Contiguous nonoverlapping windows; incomplete windows discarded. Dotted lines: nine trial blocks.', fontsize=10, color='#526071')
        fig.subplots_adjust(left=.065, right=.99, top=.82, bottom=.16, hspace=.23, wspace=.12)
        fig.savefig(out/'prediction_timescales.png', dpi=180)
        plt.close(fig)
