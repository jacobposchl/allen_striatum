"""Matched native-bin response views and explicit per-neuron reconstruction errors."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits


CONDITIONS = [('left_reward', 'Left · Reward'), ('right_reward', 'Right · Reward'),
              ('left_omission', 'Left · Omission'), ('right_omission', 'Right · Omission')]


def centered_trial_mean(values, window=5):
    """Average neighboring trial rows; use fewer rows at the two boundaries."""
    if window < 1 or window % 2 != 1 or len(values) == 0:
        raise ValueError('Expected a positive odd window and nonempty trial array')
    low = np.maximum(0, np.arange(len(values)) - window // 2)
    high = np.minimum(len(values), np.arange(len(values)) + window // 2 + 1)
    cumulative = np.concatenate([np.zeros_like(values[:1], dtype=float),
                                 np.cumsum(values, axis=0, dtype=float)], axis=0)
    denominator = (high - low).reshape((-1,) + (1,) * (values.ndim - 1))
    return (cumulative[high] - cumulative[low]) / denominator


def masked_neuron_errors(observed, predicted, reference, hidden):
    """Score unsmoothed hidden bins; zero reference error has no relative score."""
    exposure = hidden.sum((0, 2))
    mse = np.where(hidden, (predicted - observed) ** 2, 0).sum((0, 2)) / exposure
    reference_mse = np.where(hidden, (reference - observed) ** 2, 0).sum((0, 2)) / exposure
    relative = np.full_like(mse, np.nan)
    np.divide(mse, reference_mse, out=relative, where=reference_mse * exposure > 1e-10)
    return mse, relative


def build_gallery(cfg):
    from src.experiments.reconstruction.cluster_prediction import prepare

    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'plots').mkdir(exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    with threadpool_limits(limits=cfg.cpu_threads):
        data = prepare(cfg)
        del data['joint']
        trials, units = data['trials'], data['units']
        if not np.isclose(cfg.response_bin_s, data['training_cfg'].data.response_bin_s):
            raise ValueError('Requested bins must equal native model output bins')
        key = str(data['training_cfg'].data.recordings[0].date)
        with np.load(source / 'cache' / f'{key}.npz') as cache:
            factor = round(cfg.response_bin_s / data['training_cfg'].data.bin_size_s)
            counts = cache['counts'].reshape(len(trials), len(units), -1, factor).sum(-1).astype(float)
            baseline = cache['baseline_hz'].astype(float)
            scale = cache['scale_hz'].astype(float)
        model = data['reconstructed'].astype(float)
        expected = (model * scale[None, :, None] + baseline[..., None]) * cfg.response_bin_s
        physical_expected = np.maximum(expected, 0)
        np.testing.assert_allclose(
            (data['target'] * scale[None, :, None] + baseline[data['held'], :, None]) * cfg.response_bin_s,
            counts[data['held']], atol=2e-5)
        mse, relative = masked_neuron_errors(data['target'].astype(float), model[data['held']],
            data['validation']['reference_mean'][None].astype(float), data['hidden'])
        count_mse, _ = masked_neuron_errors(counts[data['held']], expected[data['held']],
            counts[data['train']].mean(0)[None], data['hidden'])
        observed_view, predicted_view = np.empty_like(counts), np.empty_like(counts)
        panel_specs, row_mapping = [], []
        for condition, title in CONDITIONS:
            rows = np.flatnonzero(trials.condition.eq(condition))
            observed_view[rows] = centered_trial_mean(counts[rows], cfg.trial_average)
            predicted_view[rows] = centered_trial_mean(physical_expected[rows], cfg.trial_average)
            held_ranks = np.flatnonzero(trials.iloc[rows].split.eq('validation')) + 1
            panel_specs.append(dict(condition=condition, title=title, rows=rows, held_ranks=held_ranks))
            for rank, row in enumerate(rows):
                members = rows[max(0, rank-cfg.trial_average//2):min(len(rows), rank+cfg.trial_average//2+1)]
                row_mapping.append(dict(condition=condition, display_row=rank+1,
                    center_stored_trial_index=int(trials.iloc[row].stored_trial_index),
                    center_split=trials.iloc[row].split, trials_averaged=len(members),
                    first_stored_trial_index=int(trials.iloc[members[0]].stored_trial_index),
                    last_stored_trial_index=int(trials.iloc[members[-1]].stored_trial_index)))
        error = predicted_view - observed_view
        scores = pd.DataFrame(dict(unit_id=units.id, region=units.ccf_acronym, cell_type=units.label,
            relative_heldout_error=relative, heldout_r2=1-relative, normalized_heldout_mse=mse,
            heldout_count_mse=count_mse, averaged_view_mse=(error**2).mean((0, 2)),
            averaged_view_bias=error.mean((0, 2)),
            negative_prediction_fraction=(expected < 0).mean((0, 2)),
            hidden_spikes=(counts[data['held']] * data['hidden']).sum((0, 2)).astype(int)))
        for spec in panel_specs:
            scores[f'{spec["condition"]}_view_mse'] = (error[spec['rows']]**2).mean((0, 2))
        scores['image'] = scores.unit_id.map(lambda unit: f'plots/unit_{unit}.png')
        scores['checkpoint_epoch'] = data['epoch']
        scores['trial_count'] = len(trials)
        scores['heldout_trial_count'] = len(data['held'])
        scores.sort_values(['relative_heldout_error', 'unit_id'], na_position='last').to_csv(output/'neuron_scores.csv', index=False)
        pd.DataFrame(row_mapping).to_csv(output/'averaging_windows.csv', index=False)
        payloads = [dict(observed=observed_view[:, n], predicted=predicted_view[:, n],
                        score=scores.iloc[n].to_dict(), panels=panel_specs) for n in range(len(units))]
    config = OmegaConf.to_container(cfg)
    if cfg.plot_workers == 1:
        for index, payload in enumerate(payloads, 1):
            plot_neuron(payload, config)
            if index % 20 == 0:
                print(f'Rendered {index}/{len(units)} neurons', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=cfg.plot_workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(plot_neuron, payload, config) for payload in payloads]
            for completed, future in enumerate(as_completed(futures), 1):
                future.result()
                if completed % 20 == 0 or completed == len(units):
                    print(f'Rendered {completed}/{len(units)} neurons', flush=True)
    missing = [name for name in scores.image if not (output/name).is_file()]
    if missing:
        raise RuntimeError(f'Missing {len(missing)} neuron figures')
    print(f'Completed {len(units)} neuron figures: {output}', flush=True)


def plot_neuron(payload, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    observed, predicted, score = payload['observed'], payload['predicted'], payload['score']
    limit = max(.1, float(max(observed.max(), predicted.max())))
    cmap = LinearSegmentedColormap.from_list('white_red', ['#ffffff', '#fee0d2', '#fc9272', '#de2d26', '#a50f15'])
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})
    fig = plt.figure(figsize=(18, 10.5))
    outer = fig.add_gridspec(2, 2, left=.065, right=.92, bottom=.10, top=.82, wspace=.16, hspace=.28)
    for (row, column), spec in zip([(0,0), (0,1), (1,0), (1,1)], payload['panels']):
        inner = outer[row, column].subgridspec(1, 2, wspace=.10)
        indices = spec['rows']
        pair = []
        for side, (values, label) in enumerate([(observed, 'Observed'), (predicted, 'Predicted')]):
            ax = fig.add_subplot(inner[0, side], sharey=pair[0] if pair else None)
            pair.append(ax)
            im = ax.imshow(np.log1p(values[indices]), cmap=cmap, vmin=0, vmax=np.log1p(limit),
                aspect='auto', interpolation='nearest', extent=(-.5, 3, len(indices)+.5, .5))
            ax.axvline(0, color='#368e41', lw=.9, alpha=.85)
            ax.set(xlim=(-.5,3), ylim=(len(indices)+.5,.5), xticks=[-.5,0,1,2,3],
                   yticks=np.unique(np.r_[1, np.arange(50,len(indices),50),len(indices)]))
            ax.set_title(label, fontsize=11)
            ax.tick_params(axis='both', labelsize=9)
            if side == 0:
                held = spec['held_ranks']
                ax.plot(np.full(len(held),-.027),held,linestyle='none',marker='_',markersize=4,
                    markeredgewidth=1,color='#2877bc',transform=ax.get_yaxis_transform(),clip_on=False)
            else:
                ax.tick_params(axis='y', left=False, labelleft=False)
        bounds = outer[row,column].get_position(fig)
        panel_error = score[f'{spec["condition"]}_view_mse']
        fig.text((bounds.x0+bounds.x1)/2, bounds.y1+.043,
                 f'{spec["title"]} · averaged-view MSE {panel_error:.3g}', ha='center', fontsize=13)
    fig.suptitle(f'December 10 · Unit {score["unit_id"]} · {score["region"]} · {score["cell_type"]}', fontsize=18, y=.985)
    relative = score['relative_heldout_error']
    relative_text = f'{relative:.3f}' if np.isfinite(relative) else 'undefined'
    fig.text(.49,.946,f'100 ms bins · centered {cfg["trial_average"]}-trial mean · log(1 + count) colors',ha='center',fontsize=12)
    fig.text(.49,.919,f'Relative held-out error: {relative_text} · averaged-view MSE: {score["averaged_view_mse"]:.3g}',ha='center',fontsize=11)
    fig.legend(handles=[Line2D([],[],color='#368e41',lw=1,label='Lick-bout onset'),
        Line2D([],[],color='#2877bc',marker='_',linestyle='none',label='Held-out center trial')],
        loc='upper center',bbox_to_anchor=(.49,.905),ncol=2,frameon=False,fontsize=9)
    fig.supxlabel('Time from lick-bout onset (s)',x=.49,y=.045,fontsize=13)
    fig.supylabel('Trial within condition (first → last)',x=.015,fontsize=13)
    cax = fig.add_axes([.943,.27,.012,.42])
    ticks = MaxNLocator(nbins=5, min_n_ticks=3).tick_values(0,limit)
    ticks = ticks[(ticks >= 0) & (ticks <= limit)]
    bar = fig.colorbar(im,cax=cax,ticks=np.log1p(ticks))
    bar.ax.set_yticklabels([f'{tick:g}' for tick in ticks])
    bar.set_label('Mean spikes per 100 ms bin · log(1 + count)',fontsize=10)
    fig.text(.49,.012,'Shared scale across this neuron’s panels. Display averages may combine training and held-out trials; ranking uses unsmoothed held-out bins.',
             ha='center',fontsize=8,color='#555555')
    fig.savefig(Path(cfg['output'])/score['image'],dpi=cfg['plot_dpi'])
    plt.close(fig)
    return int(score['unit_id'])
