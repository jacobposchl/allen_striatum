"""Spiking-feature distributions for eligible tagged and untagged striatal units."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import norm
from scipy.ndimage import gaussian_filter1d
from matplotlib.ticker import LogLocator, FuncFormatter

from src.data.intervals import intersect, merge, subtract
from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import audit_trials
from src.data.unit_filters import load_unit_filters, unit_filter_mask


GROUP_COLORS = {'CP-D1': '#d17b31', 'CP-D2': '#347eb8',
                'ACB-D1': '#9563b5', 'ACB-D2': '#239b83'}


def window_coverage(windows, exposure):
    covered = np.zeros(len(windows), dtype=bool)
    for low, high in exposure:
        covered |= (windows[:, 0] >= low) & (windows[:, 1] <= high)
    return covered


def interval_counts(spikes, intervals):
    return np.diff(np.searchsorted(spikes, intervals, side='left'), axis=1).ravel()


def spike_interval_metrics(spikes, exposure):
    """Compute ISIs and adjacent-ISI CV2 without joining across exposure gaps."""
    pieces, local_cv2 = [], []
    for low, high in np.searchsorted(spikes, exposure, side='left'):
        intervals = np.diff(spikes[low:high])
        pieces.append(intervals)
        denominator = intervals[1:] + intervals[:-1]
        valid = denominator > 0
        local_cv2.append(2 * np.abs(np.diff(intervals))[valid] / denominator[valid])
    intervals = np.concatenate(pieces) if pieces else np.empty(0)
    local = np.concatenate(local_cv2) if local_cv2 else np.empty(0)
    return intervals * 1000, dict(isi_count=len(intervals), cv2_pairs=len(local),
                                 isi_cv2=float(local.mean()) if len(local) else np.nan)


def extract_session(recording, cfg):
    units = recording.units
    keep = (units.ccf_acronym.isin(cfg.regions) & units.label.isin(cfg.labels)
            & unit_filter_mask(units, cfg.get('unit_filters')))
    units = units.loc[keep]
    if units.empty:
        return [], None, {}
    origin = float(recording.info['origin_s'])
    exposure = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
    duration = np.diff(exposure, axis=1).sum()
    raw_trials = recording.trials
    trial_bounds = raw_trials[[cfg.trial_start_column, cfg.trial_stop_column]].to_numpy(float)
    valid = np.isfinite(trial_bounds).all(axis=1) & (trial_bounds[:, 1] > trial_bounds[:, 0])
    inside = intersect(merge(trial_bounds[valid]), exposure)
    outside = subtract(exposure, inside)
    seconds = np.array([np.diff(part, axis=1).sum() for part in (inside, outside)])
    if np.any(seconds <= 0):
        raise ValueError('Both trial and non-trial exposure are required')
    np.testing.assert_allclose(seconds.sum(), duration, atol=1e-7, rtol=0)

    trials, _ = audit_trials(recording)
    action_windows = (np.minimum(trials.choice_time, trials.outcome_time).to_numpy()[:, None]
                      + np.asarray(cfg.action_window_s) + origin)
    outcome_windows = trials.outcome_time.to_numpy()[:, None] + np.asarray(cfg.outcome_window_s) + origin
    next_cue = trials.goCue_start_time.shift(-1).fillna(np.inf).to_numpy() + origin
    eligible = trials.usable.to_numpy() & trials.animal_response.isin([0, 1]).to_numpy()
    action_keep = eligible & window_coverage(action_windows, exposure) & (action_windows[:, 1] <= next_cue)
    outcome_keep = eligible & window_coverage(outcome_windows, exposure) & (outcome_windows[:, 1] <= next_cue)
    action_s = float(cfg.action_window_s[1] - cfg.action_window_s[0])
    outcome_s = float(cfg.outcome_window_s[1] - cfg.outcome_window_s[0])
    left = trials.animal_response.to_numpy()[action_keep] == 0
    rewarded = trials.rewarded.to_numpy()[outcome_keep] == 1
    if min(left.sum(), (~left).sum(), rewarded.sum(), (~rewarded).sum()) == 0:
        raise ValueError('Missing choice or outcome condition')
    rows, unit_isis = [], {}
    for unit in units.itertuples():
        spikes = recording.spikes(int(unit.source_unit_row))
        if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
            raise ValueError('Invalid spike times')
        intervals_ms, interval_metrics = spike_interval_metrics(spikes, exposure)
        unit_isis[unit.global_unit_id] = intervals_ms
        counts = np.array([interval_counts(spikes, part).sum() for part in (inside, outside)])
        session_count = interval_counts(spikes, exposure).sum()
        if counts.sum() != session_count:
            raise ValueError('Trial and non-trial spikes fail to partition behavior')
        rates = counts / seconds
        pre = interval_counts(spikes, action_windows[action_keep]) / action_s
        post = interval_counts(spikes, outcome_windows[outcome_keep]) / outcome_s
        known_side = np.isfinite(unit.ccf_ml) and unit.ccf_ml != cfg.ccf_ml_midline_um
        hemisphere = ('Left' if unit.ccf_ml < cfg.ccf_ml_midline_um else 'Right') if known_side else 'Unknown'
        left_hz, right_hz = pre[left].mean(), pre[~left].mean()
        laterality = (left_hz - right_hz) * (1 if hemisphere == 'Left' else -1) if known_side else np.nan
        rows.append(dict(global_unit_id=unit.global_unit_id, recording=recording.path.stem,
                         animal=unit.animal, session=unit.session, unit_id=unit.id,
                         region=unit.ccf_acronym, label=unit.label,
                         group='Untagged' if unit.label == 'Unlabeled' else f'{unit.ccf_acronym}-{unit.label}',
                         sorting=unit.decoder_label, default_qc=unit.default_qc,
                         default_qc_behavior=getattr(unit, 'default_qc_behavior', pd.NA), drift_ptp=unit.drift_ptp,
                         ccf_ml=unit.ccf_ml, hemisphere=hemisphere,
                         session_mean_hz=session_count/duration, session_spikes=session_count,
                         behavior_seconds=duration, trial_seconds=seconds[0], nontrial_seconds=seconds[1],
                         trial_spikes=counts[0], nontrial_spikes=counts[1],
                         trial_hz=rates[0], nontrial_hz=rates[1], trial_minus_nontrial_hz=rates[0]-rates[1],
                         left_hz=left_hz, right_hz=right_hz, ipsi_minus_contra_hz=laterality,
                         reward_hz=post[rewarded].mean(), omission_hz=post[~rewarded].mean(),
                         reward_minus_omission_hz=post[rewarded].mean()-post[~rewarded].mean(),
                         left_trials=int(left.sum()), right_trials=int((~left).sum()),
                         reward_trials=int(rewarded.sum()), omission_trials=int((~rewarded).sum()),
                         **interval_metrics))
    support = dict(recording=recording.path.stem, source_identity=recording.identity,
                   units=len(units), raw_trials=len(raw_trials),
                   invalid_trial_bounds=int((~valid).sum()), action_trials=int(action_keep.sum()),
                   outcome_trials=int(outcome_keep.sum()), trial_seconds=seconds[0], nontrial_seconds=seconds[1])
    return rows, support, unit_isis


def isi_distributions(data, unit_isis, cfg):
    """Average per-neuron log-ISI densities, then smooth with a shared bandwidth."""
    bandwidth = float(cfg.isi.log10_bandwidth)
    step = float(cfg.isi.log10_bin_width)
    if not 0 < step <= bandwidth / 2:
        raise ValueError('ISI bin width must be positive and at most half the smoothing bandwidth')
    for identity in data.global_unit_id:
        values = unit_isis[identity]
        if not len(values) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f'Log ISI distribution requires finite, positive intervals: {identity}')
    low = np.log10(min(values.min() for values in unit_isis.values())) - 5 * bandwidth
    high = np.log10(max(values.max() for values in unit_isis.values())) + 5 * bandwidth
    edges = np.arange(np.floor(low / step), np.ceil(high / step) + 1) * step
    centers = (edges[1:] + edges[:-1]) / 2
    frames = []
    for group, selected in data.groupby('group', sort=False):
        mass = np.zeros(len(centers))
        for identity in selected.global_unit_id:
            values = unit_isis[identity]
            counts = np.histogram(np.log10(values), edges)[0]
            if counts.sum() != len(values):
                raise ValueError('ISI grid does not cover every interval')
            mass += counts / len(values)
        density = gaussian_filter1d(mass / (len(selected) * step), bandwidth / step,
                                    mode='constant', truncate=4)
        np.testing.assert_allclose(density.sum() * step, 1, atol=1e-8)
        frames.append(pd.DataFrame(dict(group=group, neurons=len(selected), isi_ms=10 ** centers,
                                        density_per_log10_ms=density)))
    return pd.concat(frames, ignore_index=True)


def draw_distributions(data, isi_density, path, *, group_colors=None, rate_only=False):
    palette = group_colors if group_colors is not None else {**GROUP_COLORS, 'Untagged': '#666666'}
    colors = {group: color for group, color in palette.items()
              if data.group.eq(group).any()}
    panels = [('session_mean_hz', 'A   Mean firing rate', 'Mean firing rate (Hz)', 'Density (per Hz)'),
              ('ipsi_minus_contra_hz', 'B   Choice laterality', 'Ipsilateral − contralateral (Hz)', 'Density (per Hz)'),
              ('isi', 'C   Interspike intervals', 'ISI (ms · log scale)', 'Density (per log₁₀ ms)'),
              ('reward_minus_omission_hz', 'D   Reward outcome', 'Reward − omission (Hz)', 'Density (per Hz)'),
              ('trial_minus_nontrial_hz', 'E   Trial activity', 'Trial − non-trial (Hz)', 'Density (per Hz)'),
              ('isi_cv2', 'F   Local spike irregularity', 'CV2 per neuron', 'Density')]
    if rate_only:
        panels = [panel for panel in panels if panel[0] not in {'isi', 'isi_cv2'}]
        panels = [(metric, f'{chr(65+index)}   {title[4:]}', xlabel, ylabel)
                  for index, (metric, title, xlabel, ylabel) in enumerate(panels)]
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2 if rate_only else 3,
                             figsize=(14, 9.5) if rate_only else (19.5, 9))
    fig.subplots_adjust(left=.07 if rate_only else .055, right=.985, bottom=.08,
                        top=.84, wspace=.25, hspace=.36)
    for ax, (metric, title, xlabel, ylabel) in zip(axes.flat, panels):
        if metric == 'isi':
            for group, color in colors.items():
                part = isi_density.loc[isi_density.group.eq(group)]
                ax.plot(part.isi_ms, part.density_per_log10_ms, lw=2.3, color=color)
                ax.fill_between(part.isi_ms, part.density_per_log10_ms, color=color, alpha=.055)
            ax.set_xscale('log')
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
            ax.set(xlabel=xlabel, ylabel=ylabel,
                   xlim=(isi_density.isi_ms.min(), isi_density.isi_ms.max()), ylim=(0, None))
            ax.set_title(title, loc='left', weight='bold', pad=12)
            ax.grid(axis='y', alpha=.15)
            continue
        pooled = data[metric].dropna().to_numpy()
        scale = min(np.std(pooled, ddof=1), np.subtract(*np.percentile(pooled, [75, 25]))/1.349)
        bandwidth = max(.9*scale*len(pooled)**(-.2), .01 if metric == 'isi_cv2' else .05)
        low = 0 if metric == 'session_mean_hz' else min(0, pooled.min()) - 3*bandwidth
        high = max(0, pooled.max()) + 3*bandwidth
        if metric == 'isi_cv2':
            low, high = max(0, pooled.min() - 3*bandwidth), min(2, high)
        grid = np.linspace(low, high, 1600)
        for index, (group, color) in enumerate(colors.items()):
            values = data.loc[data.group.eq(group), metric].dropna().to_numpy()
            if len(values):
                density = norm.pdf((grid[:, None]-values)/bandwidth).mean(axis=1)/bandwidth
                # Reflection keeps the mean-rate density on its nonnegative domain.
                if metric == 'session_mean_hz':
                    density += norm.pdf((grid[:, None]+values)/bandwidth).mean(axis=1)/bandwidth
                elif metric == 'isi_cv2':
                    density += (norm.pdf((grid[:, None]+values)/bandwidth)
                                + norm.pdf((grid[:, None]-(4-values))/bandwidth)).mean(axis=1)/bandwidth
                ax.plot(grid, density, lw=2.3, color=color)
                ax.fill_between(grid, density, color=color, alpha=.055)
                ax.plot(values, np.full(len(values), .018 + index*.025), '|', color=color,
                        markersize=5, alpha=.7, transform=ax.get_xaxis_transform())
        if metric not in {'session_mean_hz', 'isi_cv2'}:
            ax.axvline(0, color='#9b9b9b', ls='--', lw=1, zorder=0)
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(low, high), ylim=(0, None))
        ax.set_title(title, loc='left', weight='bold', pad=12)
        ax.grid(axis='y', alpha=.15)
    handles = [Line2D([], [], color=color, lw=2.3,
                      label=f'{group} (n = {data.group.eq(group).sum()})')
               for group, color in colors.items()]
    fig.legend(handles=handles, frameon=False, fontsize=11, ncol=len(colors),
               loc='upper center', bbox_to_anchor=(.5, .935))
    title = 'Striatal firing rates · D1 and D2' if rate_only else 'Striatal spiking features · CP and ACB'
    fig.suptitle(title, fontsize=19, y=.985)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(cfg):
    require_compute()
    if cfg.isi.weighting != 'equal_neuron' or cfg.isi.domain != 'behavior':
        raise ValueError('ISI panels use equal neuron weights within behavioral-session exposure')
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    rows, support, unit_isis = [], [], {}
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            local, session, local_isis = extract_session(recording, cfg)
        rows.extend(local)
        unit_isis.update(local_isis)
        if session is not None:
            support.append(session)
        print(f'{path.stem}: {len(local)} units', flush=True)
    data = pd.DataFrame(rows)
    if data.empty or data.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty, unique units')
    if not np.isfinite(data.isi_cv2).all() or not data.isi_cv2.between(0, 2).all():
        raise ValueError('Every selected neuron must have a valid mean CV2 between zero and two')
    isi_density = isi_distributions(data, unit_isis, cfg)
    data.to_csv(output/'unit_firing_metrics.csv', index=False)
    pd.DataFrame(support).to_csv(output/'session_support.csv', index=False)
    isi_density.to_csv(output/'isi_distributions.csv', index=False)
    draw_distributions(data, isi_density, output/'cell_type_firing_distributions.png')
    OmegaConf.save(cfg, output/'config.yaml')
    print(data.groupby('group').agg(units=('unit_id', 'size'),
                                   sessions=('recording', 'nunique'),
                                   mean_rate_median_hz=('session_mean_hz', 'median')).to_string())


def run_session_trial_scatter(cfg):
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            units = recording.units
            units = units.loc[unit_filter_mask(units, cfg.unit_filters)
                              & units.ccf_acronym.isin(cfg.regions) & units.label.isin(cfg.labels)]
            if units.empty:
                continue
            exposure = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
            trial_table = recording.trials
            bounds = trial_table[[cfg.trial_start_column, cfg.trial_stop_column]].to_numpy(float)
            # Include every annotated trial, including no-response trials; merge overlaps.
            trials = intersect(merge(bounds), exposure)
            nontrial = subtract(exposure, trials)
            duration = np.diff(exposure, axis=1).sum()
            trial_duration = np.diff(trials, axis=1).sum()
            if not 0 < trial_duration <= duration + 1e-7:
                raise ValueError('Invalid trial exposure')
            responded = trial_table.animal_response.isin([0, 1])
            known_reward = (trial_table.rewarded_historyL.isin([0, 1])
                            & trial_table.rewarded_historyR.isin([0, 1]))
            rewarded = trial_table.rewarded_historyL.eq(1) | trial_table.rewarded_historyR.eq(1)
            conditions = {'ignore': trial_table.animal_response.eq(2),
                          'reward': responded & known_reward & rewarded,
                          'omission': responded & known_reward & ~rewarded}
            if not np.all(np.column_stack(list(conditions.values())).sum(axis=1) == 1):
                raise ValueError(f'Unclassified trial outcome in {path.name}')
            condition_intervals = {name: intersect(merge(bounds[mask]), exposure)
                                   for name, mask in conditions.items()}
            condition_seconds = {name: np.diff(part, axis=1).sum()
                                 for name, part in condition_intervals.items()}
            np.testing.assert_allclose(sum(condition_seconds.values()), trial_duration, atol=1e-6, rtol=0)
            for name, side in [('left', 0), ('right', 1)]:
                conditions[name] = trial_table.animal_response.eq(side)
                condition_intervals[name] = intersect(merge(bounds[conditions[name]]), exposure)
                condition_seconds[name] = np.diff(condition_intervals[name], axis=1).sum()
            np.testing.assert_allclose(condition_seconds['left'] + condition_seconds['right'],
                                       condition_seconds['reward'] + condition_seconds['omission'],
                                       atol=1e-6, rtol=0)
            for unit in units.itertuples():
                spikes = recording.spikes(int(unit.source_unit_row))
                session_count = int(interval_counts(spikes, exposure).sum())
                trial_count = int(interval_counts(spikes, trials).sum())
                if trial_count + interval_counts(spikes, nontrial).sum() != session_count:
                    raise ValueError('Trial/non-trial counts fail to partition the session')
                row = dict(global_unit_id=unit.global_unit_id, recording=path.stem,
                                 unit_id=unit.id, group=f'{unit.ccf_acronym}-{unit.label}',
                                 region=unit.ccf_acronym, label=unit.label, sorting=unit.decoder_label,
                                 default_qc=unit.default_qc,
                                 default_qc_behavior=getattr(unit, 'default_qc_behavior', pd.NA), drift_ptp=unit.drift_ptp,
                                 session_spikes=session_count, trial_spikes=trial_count,
                                 session_seconds=duration, trial_seconds=trial_duration,
                                 session_mean_hz=session_count/duration,
                                 trial_mean_hz=trial_count/trial_duration)
                condition_counts = {}
                for name, part in condition_intervals.items():
                    count = int(interval_counts(spikes, part).sum())
                    seconds = condition_seconds[name]
                    condition_counts[name] = count
                    row.update({f'{name}_trials': int(conditions[name].sum()),
                                f'{name}_spikes': count, f'{name}_seconds': seconds,
                                f'{name}_hz': count/seconds if seconds > 0 else np.nan})
                if sum(condition_counts[name] for name in ['ignore', 'reward', 'omission']) != trial_count:
                    raise ValueError('Condition spike counts fail to partition trials')
                if condition_counts['left'] + condition_counts['right'] != condition_counts['reward'] + condition_counts['omission']:
                    raise ValueError('Choice-side counts fail to partition responding trials')
                known_side = np.isfinite(unit.ccf_ml) and unit.ccf_ml != cfg.ccf_ml_midline_um
                row['ccf_ml'] = unit.ccf_ml
                row['hemisphere'] = ('Left' if unit.ccf_ml < cfg.ccf_ml_midline_um else 'Right') if known_side else 'Unknown'
                for name, side in [('ipsilateral', 'left' if row['hemisphere'] == 'Left' else 'right'),
                                   ('contralateral', 'right' if row['hemisphere'] == 'Left' else 'left')]:
                    row[f'{name}_hz'] = row[f'{side}_hz'] if known_side else np.nan
                rows.append(row)
    data = pd.DataFrame(rows)
    if data.empty or data.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty, unique units')
    panels = [('ignore', 'Ignore (no response)'), ('reward', 'Reward'), ('omission', 'Omission')]
    for name, _ in panels:
        data[f'{name}_plotted'] = data.session_mean_hz.gt(0) & data[f'{name}_hz'].gt(0)
    values = data[['session_mean_hz'] + [f'{name}_hz' for name, _ in panels]].to_numpy()
    values = values[np.isfinite(values) & (values > 0)]
    if not len(values):
        raise ValueError('No positive rates for log axes')
    limits = (values.min()/1.25, values.max()*1.25)
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.3), sharex=True, sharey=True, layout='constrained')
    for ax, (name, title) in zip(axes, panels):
        plotted = data.loc[data[f'{name}_plotted']]
        ax.plot(limits, limits, '--', color='#999999', lw=1.2, zorder=0)
        for group, color in GROUP_COLORS.items():
            part = plotted.loc[plotted.group.eq(group)]
            ax.scatter(part.session_mean_hz, part[f'{name}_hz'], s=45, color=color,
                       edgecolor='white', linewidth=.5, alpha=.85, label=group)
        ax.set(xscale='log', yscale='log', xlim=limits, ylim=limits, aspect='equal',
               xlabel='Mean session firing rate (Hz)',
               title=f'{title} · n = {len(plotted)}')
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            axis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
            axis.set_minor_formatter(FuncFormatter(lambda value, _: ''))
        ax.grid(which='major', alpha=.15)
        print(f'{name}: {len(plotted)} plotted; {len(data)-len(plotted)} zero-rate or unobserved units omitted.')
    axes[0].set_ylabel('Trial-window firing rate (Hz)')
    axes[0].legend(frameon=False, loc='upper left', fontsize=10)
    fig.suptitle('Session versus trial firing rate by outcome', fontsize=18)
    fig.savefig(output/'session_trial_firing_scatter.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    draw_condition_rate_scatter(data, output/'condition_firing_scatter.png')
    data.to_csv(output/'unit_firing_metrics.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    print(data.groupby('group').size().to_string())


def draw_condition_rate_scatter(data, path):
    panels = [('reward_hz', 'omission_hz', 'Reward versus omission',
               'Reward trial firing rate (Hz)', 'Omission trial firing rate (Hz)'),
              ('ipsilateral_hz', 'contralateral_hz', 'Ipsilateral versus contralateral',
               'Ipsilateral trial firing rate (Hz)', 'Contralateral trial firing rate (Hz)')]
    values = data[[field for panel in panels for field in panel[:2]]].to_numpy()
    values = values[np.isfinite(values) & (values > 0)]
    if not len(values):
        raise ValueError('No positive rates for condition scatter plots')
    limits = (values.min()/1.25, values.max()*1.25)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.4), layout='constrained')
    for ax, (x, y, title, xlabel, ylabel) in zip(axes, panels):
        plotted = data.loc[data[x].gt(0) & data[y].gt(0)]
        ax.plot(limits, limits, '--', color='#999999', lw=1.2, zorder=0)
        for group, color in GROUP_COLORS.items():
            part = plotted.loc[plotted.group.eq(group)]
            ax.scatter(part[x], part[y], s=50, color=color, edgecolor='white', linewidth=.5,
                       alpha=.85, label=f'{group} (n = {len(part)})')
        ax.set(xscale='log', yscale='log', xlim=limits, ylim=limits, aspect='equal',
               xlabel=xlabel, ylabel=ylabel, title=f'{title} · n = {len(plotted)}')
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            axis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
            axis.set_minor_formatter(FuncFormatter(lambda value, _: ''))
        ax.grid(which='major', alpha=.15)
        print(f'{title}: {len(plotted)} plotted; {len(data)-len(plotted)} nonpositive or missing pairs omitted.')
    axes[0].legend(frameon=False, loc='upper left', fontsize=10)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
