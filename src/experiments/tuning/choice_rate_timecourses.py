"""Time-sensitive neurons, population mean rate, and aligned session behavior."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import read_trials, selected_units
from src.data.unit_filters import load_unit_filters


def sliding_rates(counts, bin_edges, exposure, centers, window_seconds):
    """Average fine-bin counts over observed time, truncating windows at endpoints."""
    left = np.maximum(centers - window_seconds / 2, bin_edges[0])
    right = np.minimum(centers + window_seconds / 2, bin_edges[-1])
    cumulative_exposure = np.r_[0., np.cumsum(exposure)]
    duration = (np.interp(right, bin_edges, cumulative_exposure)
                - np.interp(left, bin_edges, cumulative_exposure))
    cumulative_counts = np.r_[0., np.cumsum(counts)]
    spikes = (np.interp(right, bin_edges, cumulative_counts)
              - np.interp(left, bin_edges, cumulative_counts))
    rates = np.divide(spikes, duration, out=np.full(len(centers), np.nan), where=duration > 0)
    # Do not fill an acquisition gap merely because its smoothing window overlaps observations.
    bins = np.searchsorted(bin_edges, centers, side='right') - 1
    rates[exposure[bins] <= 0] = np.nan
    return rates


def trial_behavior(trials, start, stop, window_trials):
    """Keep the programmed schedule and trailing outcomes of completed choice trials."""
    fields = ['id', 'start_time', 'stop_time', 'animal_response', 'rewarded',
              'auto_waterL', 'auto_waterR', 'reward_probabilityL', 'reward_probabilityR']
    trials = trials.loc[trials.start_time.lt(stop) & trials.stop_time.gt(start), fields].copy()
    if trials.empty or (np.diff(trials.start_time) <= 0).any() or (np.diff(trials.stop_time) <= 0).any():
        raise ValueError('Expected nonempty, chronologically ordered behavior trials')
    if not trials[['reward_probabilityL', 'reward_probabilityR']].apply(lambda x: x.between(0, 1)).all().all():
        raise ValueError('Invalid programmed reward probabilities')
    eligible = (trials.animal_response.isin([0, 1]) & trials.rewarded.isin([0, 1])
                & trials.auto_waterL.eq(0) & trials.auto_waterR.eq(0)
                & trials.start_time.ge(start) & trials.stop_time.le(stop))
    if eligible.sum() < window_trials:
        raise ValueError('Too few completed choice trials for the requested reward window')
    trials['reward_ratio_eligible'] = eligible
    reward_count = trials.loc[eligible, 'rewarded'].rolling(window_trials, min_periods=window_trials).sum()
    trials['window_rewards'] = reward_count
    trials['window_omissions'] = window_trials - reward_count
    # Plot the balance on a proportion axis with count-ratio ticks; 3:0 stays finite.
    trials['window_reward_fraction'] = reward_count / window_trials
    trials['reward_to_omission_ratio'] = reward_count / (window_trials - reward_count)
    trials['start_elapsed_minutes'] = (trials.start_time - start) / 60
    trials['stop_elapsed_minutes'] = (trials.stop_time - start) / 60
    return trials


def behavior_rates(recording, requested, edges, centers, cfg):
    """Smooth all observed lick events; event extrema do not define recording coverage."""
    exposure = np.diff(sum(np.clip(edges - a, 0, b - a) for a, b in requested))
    curves, counts_by_side = {}, {}
    for side in ['left', 'right']:
        events = recording.events(f'{side}_lick')
        counts = np.zeros(len(exposure), dtype=np.int64)
        expected_count = 0
        for low, high in requested:
            first, last = np.searchsorted(events, [low, high], side='left')
            counts += np.histogram(events[first:last], bins=edges)[0]
            expected_count += last - first
        assert counts.sum() == expected_count
        curves[f'{side}_lick_hz'] = sliding_rates(counts, edges, exposure, centers, cfg.lick_smoothing_seconds)
        counts_by_side[f'{side}_licks'] = expected_count
    return curves, counts_by_side


def session_rates(recording, units, cfg):
    requested = recording.intervals(cfg.domain)
    if len(requested) == 0:
        raise ValueError('The requested recording interval is empty')
    start, stop = requested[0, 0], requested[-1, 1]
    domain = intersect(requested, recording._interval('spikes/domain'))
    edges = np.r_[np.arange(0, stop - start, cfg.bin_seconds), stop - start] + start
    display_edges = np.r_[np.arange(0, stop - start, cfg.display_step_seconds), stop - start] + start
    centers = (display_edges[:-1] + display_edges[1:]) / 2
    cumulative_exposure = sum(np.clip(edges - a, 0, b - a) for a, b in domain)
    exposure = np.diff(cumulative_exposure)
    if not np.any(exposure > 0):
        raise ValueError('No observed spike exposure in the requested interval')
    np.testing.assert_allclose(exposure.sum(), np.diff(domain, axis=1).sum())
    rates = np.empty((len(units), len(centers)))
    population_counts = np.zeros(len(exposure), dtype=np.int64)
    means = []
    for row, unit in enumerate(units.itertuples()):
        spikes = recording.spikes(int(unit.source_unit_row), start=start, end=stop)
        counts = np.zeros(len(exposure), dtype=np.int64)
        expected_count = 0
        for low, high in domain:
            first, last = np.searchsorted(spikes, [low, high], side='left')
            counts += np.histogram(spikes[first:last], bins=edges)[0]
            expected_count += last - first
        assert counts.sum() == expected_count
        population_counts += counts
        rates[row] = sliding_rates(counts, edges, exposure, centers, cfg.smoothing_seconds)
        means.append(expected_count / exposure.sum())
        # Check edge and interior averages independently using explicit fine-bin overlap weights.
        for column in np.unique([0, len(centers) // 2, len(centers) - 1]):
            if np.isnan(rates[row, column]):
                continue
            low = max(start, centers[column] - cfg.smoothing_seconds / 2)
            high = min(stop, centers[column] + cfg.smoothing_seconds / 2)
            overlap = np.maximum(0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low))
            weights = overlap / np.diff(edges)
            np.testing.assert_allclose(rates[row, column], counts @ weights / (exposure @ weights), atol=1e-7)
    units = units.copy()
    units['behavior_mean_rate_hz'] = means
    np.testing.assert_allclose(rates.mean(axis=0),
                               sliding_rates(population_counts, edges, exposure, centers, cfg.smoothing_seconds) / len(units),
                               equal_nan=True)
    licking, event_counts = behavior_rates(recording, requested, edges, centers, cfg)
    traces = pd.DataFrame(dict(elapsed_minutes=(centers - start) / 60,
                               population_mean_rate_hz=rates.mean(axis=0), **licking))
    trials = trial_behavior(read_trials(recording, 0), start, stop, int(cfg.reward_window_trials))
    return dict(recording=recording.path.stem, units=units, rates=rates,
                minutes=(display_edges - start) / 60, exposure_seconds=float(exposure.sum()),
                start_source_s=float(start), stop_source_s=float(stop),
                traces=traces, trials=trials, event_counts=event_counts)


def draw_session(panel, selected_ids, norm, cfg, path):
    units, rates, minutes = panel['units'], panel['rates'], panel['minutes']
    selected = units.global_unit_id.isin(selected_ids).to_numpy()
    colors = {'D1': '#d17b31', 'D2': '#347eb8', 'Unlabeled': '#777777'}
    side_colors = {'left': '#3078b5', 'right': '#d27a22'}
    term_labels = {'side': 'C', 'outcome': 'O', 'interaction': 'I'}
    top_height = max(1.5, .23 * selected.sum())
    traces, trials = panel['traces'], panel['trials']
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}):
        figure_height = top_height + 6.3
        fig = plt.figure(figsize=(12, figure_height))
        grid = fig.add_gridspec(6, 3, width_ratios=[.018, 1, .025],
                               height_ratios=[top_height, .8, .7, .7, .7, .8],
                               left=.235, right=.94, bottom=.48 / figure_height,
                               top=1 - .87 / figure_height, wspace=.025, hspace=.35)
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('#cccccc')
        part = units.loc[selected]
        strip, heatmap = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
        n = len(part)
        strip.imshow(np.array([to_rgb(colors[label]) for label in part.label])[:, None, :],
                     aspect='auto', interpolation='nearest', extent=(0, 1, n + .5, .5))
        mesh = heatmap.pcolormesh(minutes, np.arange(n + 1) + .5, rates[selected],
                                 cmap=cmap, norm=norm, shading='flat', rasterized=True)
        heatmap.set(xlim=(minutes[0], minutes[-1]), ylim=(n + .5, .5), yticks=[])
        heatmap.xaxis.set_major_locator(MaxNLocator(nbins=7))
        labels = [f'{unit.id} · {unit.region} · {term_labels[unit.sensitive_term]} · {unit.sensitivity_hz:.2f}'
                  for unit in part.itertuples()]
        strip.set(xticks=[], ylim=(n + .5, .5), yticks=np.arange(n) + 1, yticklabels=labels)
        strip.tick_params(axis='y', labelsize=8, length=0, pad=6)
        strip.set_title('Unit · region · term · ΔHz', fontsize=8, loc='right', pad=11)
        strip.spines[['top', 'right', 'left']].set_visible(False)
        heatmap.set_title(f'Highest time sensitivity (n={n})', loc='left', fontsize=11)
        heatmap.tick_params(labelbottom=False)
        ticks = [norm.vmin] + [10.**power for power in range(-4, 5)
                               if norm.vmin < 10.**power <= norm.vmax]
        bar = fig.colorbar(mesh, cax=fig.add_subplot(grid[0, 2]), ticks=ticks)
        bar.set_ticklabels([f'≤{ticks[0]:g}'] + [f'{value:g}' for value in ticks[1:]])
        bar.ax.yaxis.set_minor_locator(NullLocator())
        bar.ax.tick_params(labelsize=8)
        bar.set_label('Hz (log scale)', fontsize=9)
        axes = [fig.add_subplot(grid[row, 1], sharex=heatmap) for row in range(1, 6)]
        population_ax, probability_ax, right_ax, left_ax, outcome_ax = axes
        population_ax.plot(traces.elapsed_minutes, traces.population_mean_rate_hz, color='#293643', lw=1.3)
        population_ax.set(ylabel=f'Population mean\nHz · n={len(units)}', ylim=(0, None))
        schedule_time = np.r_[trials.start_elapsed_minutes, min(minutes[-1], trials.stop_elapsed_minutes.iloc[-1])]
        for side, field in [('left', 'reward_probabilityL'), ('right', 'reward_probabilityR')]:
            probability_ax.step(schedule_time, np.r_[trials[field], trials[field].iloc[-1]],
                                where='post', color=side_colors[side], lw=1.3, label=side.capitalize())
        probability_ax.set(ylabel='Reward\nprobability', ylim=(-.03, 1.03), yticks=[0, .5, 1])
        probability_ax.legend(loc='upper right', ncol=2, frameon=False, fontsize=8, handlelength=1.5)
        lick_max = max(float(traces.left_lick_hz.max()), float(traces.right_lick_hz.max()), .1)
        for ax, side in [(right_ax, 'right'), (left_ax, 'left')]:
            ax.plot(traces.elapsed_minutes, traces[f'{side}_lick_hz'], color=side_colors[side], lw=1.2)
            ax.set(ylabel=f'{side.capitalize()} licks\nlicks/s', ylim=(0, lick_max * 1.08))
        eligible = trials.loc[trials.reward_ratio_eligible]
        outcome_ax.step(np.r_[eligible.stop_elapsed_minutes, minutes[-1]],
                        np.r_[eligible.window_reward_fraction, eligible.window_reward_fraction.iloc[-1]],
                        where='post', color='#2b8a70', lw=1)
        window = int(cfg.reward_window_trials)
        outcome_ax.set(ylabel=f'Rewards : omissions\n(last {window} choice trials)', ylim=(-.08, 1.08),
                       yticks=np.arange(window + 1) / window,
                       yticklabels=[f'{reward}:{window - reward}' for reward in range(window + 1)],
                       xlabel='Elapsed behavior-session time (min)')
        for ax in axes:
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#d4d8dc')
            ax.set_axisbelow(True)
            ax.grid(color='#e8ebee', lw=.6)
            ax.tick_params(axis='both', labelsize=8, length=0, pad=5)
            ax.yaxis.label.set_size(9)
            ax.yaxis.set_label_coords(-.105, .5)
        for ax in [population_ax, right_ax, left_ax]:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
        animal, date, *_ = panel['recording'].split('_')
        fig.suptitle(f'{animal} · {date}', y=1 - .04 / figure_height, fontsize=14)
        fig.legend(handles=[Patch(facecolor=color, label='Untagged' if label == 'Unlabeled' else label)
                            for label, color in colors.items()],
                   loc='upper center', bbox_to_anchor=(.58, 1 - .31 / figure_height),
                   ncol=3, frameon=False, fontsize=9)
        fig.savefig(path, dpi=cfg.dpi, bbox_inches='tight', pad_inches=.08)
        plt.close(fig)


def run(cfg):
    numeric = [cfg.bin_seconds, cfg.smoothing_seconds, cfg.lick_smoothing_seconds,
               cfg.display_step_seconds, cfg.log_rate_floor_hz]
    if not np.isfinite(numeric).all() or min(numeric) <= 0 or cfg.top_neurons < 1:
        raise ValueError('Window, bin, rate-floor, and selection settings must be positive')
    if cfg.reward_window_trials < 1 or int(cfg.reward_window_trials) != cfg.reward_window_trials:
        raise ValueError('The reward window must contain a positive integer number of trials')
    source = resolve(cfg.source_results)
    fitted = pd.read_csv(source / 'unit_contrasts.csv')
    source_cfg = OmegaConf.load(source / 'config.yaml')
    support = pd.read_csv(source / 'session_support.csv').set_index('recording')
    cfg.unit_filters = load_unit_filters(cfg.get('unit_filters'))
    cfg.recording_root = source_cfg.recording_root
    changes = pd.DataFrame({term: (fitted[f'time_adjusted_{term}_beta'] - fitted[f'{term}_beta']).abs()
                            for term in ['side', 'outcome', 'interaction']})
    if not np.isfinite(changes).all().all():
        raise ValueError('Every fitted neuron must have finite time-sensitivity coefficients')
    fitted['sensitivity_hz'] = changes.max(axis=1)
    fitted['sensitive_term'] = changes.idxmax(axis=1)
    fitted = fitted.sort_values(['sensitivity_hz', 'global_unit_id'], ascending=[False, True])
    selected = fitted.head(int(cfg.top_neurons)).copy()
    panels = []
    for recording_id in sorted(selected.recording.unique()):
        with Recording(resolve(cfg.recording_root) / f'{recording_id}.h5') as recording:
            if recording.identity != support.loc[recording_id, 'source_identity']:
                raise ValueError('Recording source differs from the fitted regression')
            _, units = selected_units(recording, regions=list(source_cfg.regions), unit_filters=cfg.unit_filters)
            units = units.loc[units.label.isin(source_cfg.labels)]
            local = fitted.loc[fitted.recording.eq(recording_id)]
            if set(units.global_unit_id) != set(local.global_unit_id):
                raise ValueError('Population eligibility differs from the fitted regression')
            units = units.merge(local[['global_unit_id', 'sensitivity_hz', 'sensitive_term']],
                                on='global_unit_id', validate='one_to_one')
            units = units.sort_values(['sensitivity_hz', 'global_unit_id'], ascending=[False, True]).reset_index(drop=True)
            units['region'] = units.ccf_acronym
            panels.append(session_rates(recording, units, cfg))
        print(f'{recording_id}: {selected.recording.eq(recording_id).sum()} selected / {len(units)} population neurons', flush=True)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    limit = max(float(np.nanmax(panel['rates'])) for panel in panels)
    cfg.log_rate_max_hz = max(limit, 10 * cfg.log_rate_floor_hz)
    norm = LogNorm(vmin=cfg.log_rate_floor_hz, vmax=cfg.log_rate_max_hz, clip=True)
    selected['selection_rank'] = np.arange(len(selected)) + 1
    selected[['selection_rank', 'global_unit_id', 'recording', 'unit_id', 'region', 'label',
              'sensitive_term', 'sensitivity_hz']].to_csv(output / 'selected_neurons.csv', index=False)
    rows, coverage, timecourses, trial_tables = [], [], [], []
    for panel in panels:
        units = panel['units']
        units['population_rank'] = np.arange(len(units)) + 1
        units['selected'] = units.global_unit_id.isin(selected.global_unit_id)
        units['recording'] = panel['recording']
        rows.append(units[['global_unit_id', 'recording', 'id', 'region', 'label', 'drift_ptp',
                           'population_rank', 'selected', 'sensitive_term', 'sensitivity_hz', 'behavior_mean_rate_hz']])
        coverage.append(dict(recording=panel['recording'], source_identity=support.loc[panel['recording'], 'source_identity'],
                             population_neurons=len(units), selected_neurons=int(units.selected.sum()),
                             start_source_s=panel['start_source_s'], stop_source_s=panel['stop_source_s'],
                             observed_seconds=panel['exposure_seconds'], duration_minutes=panel['minutes'][-1],
                             display_columns=panel['rates'].shape[1], **panel['event_counts'],
                             choice_trials=int(panel['trials'].reward_ratio_eligible.sum()),
                             no_response_trials=int(panel['trials'].animal_response.eq(2).sum())))
        timecourses.append(panel['traces'].assign(recording=panel['recording']))
        trial_tables.append(panel['trials'].assign(recording=panel['recording']))
        draw_session(panel, set(selected.global_unit_id), norm, cfg, output / f'{panel["recording"]}.png')
    pd.concat(rows, ignore_index=True).to_csv(output / 'population_neuron_order.csv', index=False)
    pd.DataFrame(coverage).to_csv(output / 'recording_coverage.csv', index=False)
    pd.concat(timecourses, ignore_index=True).to_csv(output / 'population_behavior_timecourses.csv', index=False)
    pd.concat(trial_tables, ignore_index=True).to_csv(output / 'trial_behavior.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(f'Saved {len(panels)} recording figures; shared log color range {norm.vmin:g}–{norm.vmax:.2f} Hz')
