"""One PCA per recording, fitted to complete 100 ms bins within annotated trials.

All eligible responding trials contribute their observed bins equally. Trial
lengths are not normalized. Bout events annotate trajectories but never define
fitting windows or trial eligibility.
"""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from src.data.intervals import intersect
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.tuning.choice_bout_duration import choice_bouts


CONDITIONS = [(0, 1, 'Left · reward', '#258767', '-'),
              (0, 0, 'Left · omission', '#C77835', '-'),
              (1, 1, 'Right · reward', '#258767', '--'),
              (1, 0, 'Right · omission', '#C77835', '--')]


def trial_bin_grid(starts, stops, width):
    """Return independent half-open bin boundaries and ragged-trial offsets."""
    starts, stops = np.asarray(starts, float), np.asarray(stops, float)
    if (not np.isfinite(width) or width <= 0 or starts.shape != stops.shape
            or not np.isfinite(starts).all() or not np.isfinite(stops).all()
            or np.any(stops <= starts)):
        raise ValueError('Trial boundaries and bin width must be finite and increasing')
    lengths = np.floor((stops-starts)/width+1e-9).astype(int)
    if np.any(lengths < 1):
        raise ValueError('Every selected trial must contain a complete bin')
    offsets = np.r_[0, np.cumsum(lengths)]
    left = np.concatenate([start+np.arange(n)*width for start, n in zip(starts, lengths)])
    right = left+width
    if np.any(right[offsets[1:]-1] > stops+1e-8):
        raise ValueError('A retained bin extends beyond its trial')
    return left, right, offsets


def trial_coverage(starts, stops, bounds):
    covered = np.zeros(len(starts), bool)
    for low, high in bounds:
        covered |= (starts >= low) & (stops <= high)
    return covered


def binned_trial_rates(spike_trains, left, right):
    return np.column_stack([(np.searchsorted(spikes, right, side='left')
                             - np.searchsorted(spikes, left, side='left'))/(right-left)
                            for spikes in spike_trains])


def fit_population_pca(rates, standardize=True):
    matrix = rates.reshape(-1, rates.shape[-1])
    center, spread = matrix.mean(0), matrix.std(0)
    active = spread > 1e-12
    if active.sum() < 2:
        raise ValueError('PCA requires at least two units with nonconstant activity')
    scale = spread[active] if standardize else np.ones(active.sum())
    scaled = (matrix[:, active]-center[active])/scale
    model = PCA(svd_solver='full').fit(scaled)
    scores = model.transform(scaled).reshape(*rates.shape[:-1], -1)
    return model, scores, active, center, spread, scale


def condition_mask(trials, side, rewarded):
    return (trials.choice_side.eq(side) & trials.rewarded.eq(rewarded)).to_numpy()


def duration_examples(trials, mask, quantiles):
    """Select distinct trials near requested duration quantiles, never by PCA shape."""
    indices = np.flatnonzero(mask & trials.bout_duration_s.notna().to_numpy())
    if not len(indices):
        return np.array([], dtype=int)
    ordered = indices[np.argsort(trials.iloc[indices].bout_duration_s.to_numpy(), kind='stable')]
    return ordered[np.unique(np.rint(np.asarray(quantiles)*(len(ordered)-1)).astype(int))]


def plot_session(session, trials, scores, centers, offsets, variance, unit_count, width, output):
    durations = trials.bout_duration_s.dropna()
    norm = Normalize(0, max(float(durations.max()) if len(durations) else 0, .1))
    cmap = plt.get_cmap('viridis')
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), sharex=True, sharey=True)
    for ax, (side, rewarded, label, _, _) in zip(axes.flat, CONDITIONS):
        mask = condition_mask(trials, side, rewarded)
        indices = duration_examples(trials, mask, [.2, .5, .8])
        for index in indices:
            trial = trials.iloc[index]
            a, b = offsets[index:index+2]
            curve, times = scores[a:b, :2], centers[a:b]
            color = cmap(norm(trial.bout_duration_s))
            ax.plot(curve[:, 0], curve[:, 1], color=color, lw=1.15, alpha=.8)
            ax.scatter(*curve[0], facecolors='white', edgecolors=[color], s=45, zorder=5)
            ax.scatter(*curve[-1], color=color, marker='x', s=45, zorder=5)
            for event, marker in [('cue_s', 'o'), ('onset_s', '^'), ('offset_s', 's')]:
                stamp = trial[event]
                if times[0]-width/2 <= stamp < times[-1]+width/2:
                    point = [np.interp(stamp, times, curve[:, dim]) for dim in (0, 1)]
                    ax.scatter(*point, color=color, marker=marker, edgecolors='white',
                               linewidth=.7, s=55, zorder=6)
        ax.set_title(f'{label} · {mask.sum()} trials · {len(indices)} shown', fontsize=12)
        ax.set_xlabel(f'PC1 ({variance[0]*100:.1f}%)')
        ax.set_ylabel(f'PC2 ({variance[1]*100:.1f}%)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_aspect('equal', adjustable='box')
    handles = [Line2D([], [], color='#555555', marker=marker, ls='',
                      markerfacecolor='white' if marker=='o' and label=='First bin' else '#555555',
                      label=label)
               for marker, label in [('o', 'First bin'), ('x', 'Last bin'),
                                     ('o', 'Go cue'), ('^', 'Bout onset'), ('s', 'Bout offset')]]
    fig.suptitle(f'{session} · {unit_count} units\nAnnotated trial start → end · individual trajectories', fontsize=17)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .925), ncol=5, frameon=False)
    fig.subplots_adjust(top=.82, bottom=.08, left=.08, right=.86, hspace=.3, wspace=.2)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.9,.22,.018,.48]),
                 label='Choice-bout duration (s)')
    fig.savefig(output/'individual_trial_trajectories.png', dpi=170, facecolor='white')
    plt.close(fig)


def analyze_recording(path, cfg, output):
    with Recording(path) as recording:
        origin = float(recording.info['origin_s'])
        session = f'{recording.info["animal"]} · {recording.info["session"][:10]}'
        audit, units = selected_units(recording, cfg.regions, unit_filters=cfg.unit_filters)
        trials, _ = audit_trials(recording)
        # Only the bout boundaries/status are used; no bout-aligned response window.
        bouts = choice_bouts(recording, OmegaConf.create(dict(bout_gap_s=cfg.bout_gap_s, window_s=[0., 0.])))
        trials = trials.merge(bouts[['stored_trial_index', 'onset_s', 'offset_s', 'duration_s', 'status']],
                              on='stored_trial_index', validate='one_to_one')
        trials['choice_side'] = trials.animal_response
        trials['cue_s'] = trials.goCue_start_time
        trials['bout_duration_s'] = trials.duration_s.where(trials.status.eq('included'))
        bounds = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))-origin
        width = float(cfg.bin_size_s)
        if not np.isfinite(width) or width <= 0:
            raise ValueError('bin_size_s must be positive and finite')
        covered = trial_coverage(trials.start_time.to_numpy(), trials.stop_time.to_numpy(), bounds)
        selected = (trials.usable & trials.animal_response.isin([0, 1])
                    & trials.stop_time.sub(trials.start_time).ge(width)).to_numpy() & covered
        trials['pca_fit_trial'] = selected
        trials['pca_window_covered'] = covered
        fit_trials = trials.loc[selected].reset_index(drop=True)
        if not len(fit_trials):
            raise ValueError(f'No eligible responding trials: {path.name}')
        if np.any(fit_trials.start_time.to_numpy()[1:] < fit_trials.stop_time.to_numpy()[:-1]-1e-8):
            raise ValueError('Annotated trial intervals overlap')
        left, right, offsets = trial_bin_grid(fit_trials.start_time.to_numpy(),
                                             fit_trials.stop_time.to_numpy(), width)
        centers = (left+right)/2
        spike_trains = [recording.spikes(int(unit.source_unit_row))-origin for unit in units.itertuples()]
        if len(spike_trains) < 2:
            raise ValueError(f'Fewer than two eligible units: {path.name}')
        rates = binned_trial_rates(spike_trains, left, right)
        model, scores, active, center, spread, scale = fit_population_pca(rates, cfg.standardize_units)
        unit_info = units.copy()
        unit_info['used_in_pca'] = active
        unit_info['fit_mean_hz'] = center
        unit_info['fit_sd_hz'] = spread
        units = units.loc[active].reset_index(drop=True)
        fit_trials['fit_bins'] = np.diff(offsets)
        fit_trials['last_bin_end_s'] = right[offsets[1:]-1]
        fit_trials['discarded_tail_s'] = np.maximum(0,fit_trials.stop_time-fit_trials.last_bin_end_s)
        fit_trials['bout_offset_after_trial_end'] = fit_trials.offset_s.gt(fit_trials.stop_time)
        trials = trials.merge(fit_trials[['stored_trial_index','fit_bins','last_bin_end_s','discarded_tail_s',
                                         'bout_offset_after_trial_end']],on='stored_trial_index',how='left',validate='one_to_one')
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output.parent.parent/'cache'/f'{path.stem}.npz',
                            unit_ids=units.global_unit_id.to_numpy(str), mean_hz=center[active], scale_hz=scale,
                            pca_center=model.mean_, components=model.components_,
                            explained_variance_ratio=model.explained_variance_ratio_,
                            scores=scores.astype(np.float32), bin_centers_s=centers, trial_bin_offsets=offsets,
                            trial_indices=fit_trials.stored_trial_index.to_numpy())
        plot_session(session, fit_trials, scores, centers, offsets, model.explained_variance_ratio_, len(units), width, output)
        audit = audit.merge(unit_info[['global_unit_id', 'used_in_pca', 'fit_mean_hz', 'fit_sd_hz']],
                            on='global_unit_id', how='left', validate='one_to_one')
        audit['used_in_pca'] = audit.used_in_pca.eq(True)
        audit['recording_id'] = path.stem
        trials['recording_id'] = path.stem
        loadings = units[['global_unit_id', 'id', 'decoder_label', 'ccf_acronym', 'label']].copy()
        loadings['recording_id'] = path.stem
        for pc in range(min(10, len(model.components_))):
            loadings[f'PC{pc+1}'] = model.components_[pc]
        cumulative = np.cumsum(model.explained_variance_ratio_)
        summary = dict(recording_id=path.stem, session=session, eligible_units=len(unit_info), pca_units=len(units),
                       constant_units_excluded=int((~active).sum()), fit_trials=len(fit_trials), fit_bins=len(rates),
                       min_trial_bins=int(np.diff(offsets).min()), max_trial_bins=int(np.diff(offsets).max()),
                       median_trial_bins=float(np.median(np.diff(offsets))),
                       discarded_tail_total_s=float(fit_trials.discarded_tail_s.sum()),
                       bouts_beyond_trial_end=int(fit_trials.bout_offset_after_trial_end.sum()),
                       first_two_variance=cumulative[1], first_three_variance=cumulative[min(2,len(cumulative)-1)],
                       components_for_80_percent=int(np.searchsorted(cumulative, .8)+1))
        for side, rewarded, label, _, _ in CONDITIONS:
            summary[label.lower().replace(' · ', '_')+'_trials'] = int(condition_mask(fit_trials, side, rewarded).sum())
        variance = pd.DataFrame(dict(recording_id=path.stem, component=np.arange(1, len(cumulative)+1),
                                     fraction=model.explained_variance_ratio_, cumulative_fraction=cumulative))
        print(f'{session}: {len(units)} units, {len(fit_trials)} trials, {len(rates)} bins; PCs 1–2 {100*cumulative[1]:.1f}%', flush=True)
        examples = []
        for side, rewarded, label, color, style in CONDITIONS:
            indices = duration_examples(fit_trials, condition_mask(fit_trials,side,rewarded), [.5])
            if len(indices):
                i = indices[0]
                a,b = offsets[i:i+2]
                examples.append((scores[a:b,:2],color,style))
        return summary, variance, audit, trials, loadings, examples


def plot_overview(summaries, examples, output):
    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    for ax, summary, curves in zip(axes.flat, summaries, examples):
        for curve, color, style in curves:
            ax.plot(curve[:,0],curve[:,1],color=color,ls=style,lw=.8,alpha=.8)
            ax.scatter(*curve[0],facecolors='white',edgecolors=color,s=40,zorder=5)
            ax.scatter(*curve[-1],color=color,marker='x',s=40,zorder=5)
        ax.set_title(f'{summary["session"]} · {summary["pca_units"]} units\n'
                     f'PC1 + PC2: {100*summary["first_two_variance"]:.1f}%', fontsize=11)
        ax.set(xlabel='PC1', ylabel='PC2')
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_aspect('equal', adjustable='datalim')
    for ax in list(axes.flat)[len(summaries):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=c, ls=s, lw=2, label=l) for _, _, l, c, s in CONDITIONS]
    handles += [Line2D([],[],color='#555555',marker='o',markerfacecolor='white',ls='',label='First bin'),
                Line2D([],[],color='#555555',marker='x',ls='',label='Last bin')]
    fig.suptitle('PCA fitted to annotated trial start → end\nOne representative trial per condition', fontsize=20, y=.99)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .95), ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .925), h_pad=2.2, w_pad=2)
    fig.savefig(output/'session_pca_overview.png', dpi=170, facecolor='white')
    plt.close(fig)


def plot_cumulative_variance(output):
    """Plot existing fits; unavailable components remain masked rather than padded."""
    output = resolve(output)
    summary = pd.read_csv(output/'session_summary.csv')
    variance = pd.read_csv(output/'variance_explained.csv')
    maximum = int(summary.pca_units.max())
    values = np.full((len(summary), maximum), np.nan)
    for row, session in enumerate(summary.itertuples()):
        part = variance.loc[variance.recording_id.eq(session.recording_id)].sort_values('component')
        np.testing.assert_array_equal(part.component, np.arange(1, session.pca_units+1))
        cumulative = part.cumulative_fraction.to_numpy()
        if not np.isfinite(cumulative).all() or np.any(np.diff(cumulative) < -1e-10):
            raise ValueError(f'Invalid cumulative variance for {session.recording_id}')
        np.testing.assert_allclose(cumulative[-1], 1., atol=1e-8)
        values[row, :len(part)] = cumulative*100
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#EEEEEE')
    fig, ax = plt.subplots(figsize=(13, 7.2), layout='constrained')
    im = ax.imshow(np.ma.masked_invalid(values), aspect='auto', interpolation='nearest',
                   cmap=cmap, vmin=0, vmax=100,
                   extent=(.5, maximum+.5, len(summary)-.5, -.5))
    ax.set_yticks(np.arange(len(summary)), summary.session, fontsize=11)
    ax.set_xticks([1]+list(range(10, maximum+1, 10)))
    ax.set(xlabel='PCs', ylabel='Session', title='Cumulative variance explained')
    ax.axvline(10, color='white', linestyle=':', linewidth=1.8)
    for row, session in enumerate(summary.itertuples()):
        label = f'{values[row, 9]:.1f}%' if session.pca_units >= 10 else f'N/A ({session.pca_units} PCs)'
        ax.text(11.5, row, label, va='center', ha='left', fontsize=10,
                color='white' if session.pca_units >= 10 else '#444444',
                bbox=dict(facecolor='#222222' if session.pca_units >= 10 else '#EEEEEE',
                          alpha=.65 if session.pca_units >= 10 else 1, edgecolor='none', pad=2.5))
    ax.title.set_fontsize(18)
    ax.xaxis.label.set_fontsize(13)
    ax.yaxis.label.set_fontsize(13)
    ax.set_yticks(np.arange(.5, len(summary)-.5), minor=True)
    ax.grid(which='minor', axis='y', color='white', linewidth=1.3)
    ax.tick_params(which='minor', left=False)
    ax.spines[['top', 'right']].set_visible(False)
    colorbar = fig.colorbar(im, ax=ax, pad=.025, fraction=.035)
    colorbar.set_label('Cumulative variance explained (%)', fontsize=12)
    colorbar.set_ticks(np.arange(0, 101, 20))
    path = output/'cumulative_variance_heatmap.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    return path


def run(cfg):
    cfg = OmegaConf.merge(cfg, dict(unit_filters=load_unit_filters(cfg.get('unit_filters'))))
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    OmegaConf.save(cfg, output/'resolved_config.yaml')
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise FileNotFoundError(f'No recordings in {cfg.recording_root}')
    summaries, variances, audits, trials, loadings, examples = [], [], [], [], [], []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for path in paths:
            result = analyze_recording(path, cfg, output/'sessions'/path.stem)
            for destination, value in zip((summaries, variances, audits, trials, loadings, examples), result):
                destination.append(value)
    pd.DataFrame(summaries).to_csv(output/'session_summary.csv', index=False)
    for name, frames in [('variance_explained', variances), ('unit_selection', audits),
                         ('trials', trials), ('unit_loadings', loadings)]:
        pd.concat(frames, ignore_index=True).to_csv(output/f'{name}.csv', index=False)
    plot_overview(summaries, examples, output)
    plot_cumulative_variance(output)
