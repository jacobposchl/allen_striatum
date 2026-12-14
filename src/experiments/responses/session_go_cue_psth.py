"""Raw, trial-averaged cue PSTHs on a common logarithmic Hz color scale."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, FuncFormatter
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters


GROUP_COLORS = {'CP-D1': '#d17b31', 'CP-D2': '#347eb8',
                'ACB-D1': '#9563b5', 'ACB-D2': '#239b83'}


def cue_psth(spikes, absolute_edges, bin_width_s):
    counts = np.diff(np.searchsorted(spikes, absolute_edges, side='left'), axis=1)
    total = np.diff(np.searchsorted(spikes, absolute_edges[:, [0, -1]], side='left'), axis=1).sum()
    if counts.sum() != total:
        raise ValueError('Binned counts do not match complete window counts')
    return counts.mean(axis=0)/bin_width_s


def cue_trial_windows(recording, edges):
    """Use complete observed cue windows, regardless of trial outcome or choice."""
    trials = recording.trials
    cues = trials.goCue_start_time.to_numpy(float)
    exposure = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
    valid = (np.isfinite(cues) & (cues >= trials.start_time.to_numpy(float))
             & (cues < trials.stop_time.to_numpy(float)))
    covered = np.zeros(len(cues), bool)
    for low, high in exposure:
        covered |= (cues + edges[0] >= low) & (cues + edges[-1] <= high)
    keep = valid & covered
    return trials.loc[keep].copy(), cues[keep, None] + edges


def extract_session(recording, cfg, edges):
    _, units = selected_units(recording, regions=cfg.regions, unit_filters=cfg.unit_filters)
    units = units.loc[units.label.isin(cfg.labels)].copy().reset_index(drop=True)
    units['group'] = units.ccf_acronym.astype(str) + '-' + units.label.astype(str)
    selected, absolute_edges = cue_trial_windows(recording, edges)
    if len(units) and not len(selected):
        raise ValueError(f'No fully observed go-cue windows: {recording.path.name}')
    rates = np.empty((len(units), len(edges)-1))
    for index, unit in enumerate(units.itertuples()):
        spikes = recording.spikes(int(unit.source_unit_row))
        if not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
            raise ValueError('Invalid spike timestamps')
        rates[index] = cue_psth(spikes, absolute_edges, float(cfg.bin_size_s))
    units['psth_mean_hz'] = rates.mean(axis=1)
    units['group_order'] = units.group.map({name: i for i, name in enumerate(cfg.group_order)})
    if units.group_order.isna().any():
        raise ValueError('A selected group has no row ordering')
    order = units.sort_values(['group_order', 'psth_mean_hz', 'id'],
                              ascending=[True, False, True], kind='stable').index
    units = units.loc[order].reset_index(drop=True)
    units['plot_row'] = np.arange(len(units)) + 1
    units['recording_file'] = recording.path.stem
    rates = rates[order]
    responded = selected.animal_response.isin([0, 1])
    rewarded = selected.rewarded_historyL.eq(1) | selected.rewarded_historyR.eq(1)
    summary = dict(recording=recording.path.stem, animal=recording.info['animal'],
                   session=str(recording.info['session'])[:10], units=len(units),
                   raw_trials=len(recording.trials), included_trials=len(selected),
                   excluded_trials=len(recording.trials)-len(selected),
                   reward_trials=int((responded & rewarded).sum()),
                   omission_trials=int((responded & ~rewarded).sum()),
                   no_response_trials=int(selected.animal_response.eq(2).sum()))
    return units, rates, summary


def draw_session(units, rates, summary, edges, limits, path):
    n_units = len(units)
    title = f"{summary['animal']} · {summary['session']}"
    if not n_units:
        fig, ax = plt.subplots(figsize=(10, 3), layout='constrained')
        ax.axis('off')
        ax.set_title(title, fontsize=16)
        ax.text(.5, .5, 'No D1/D2-labeled CP/ACB units pass the shared filters',
                transform=ax.transAxes, ha='center', va='center', fontsize=13)
    else:
        height = max(3.8, 2.1 + .15*n_units)
        fig = plt.figure(figsize=(10.5, height), layout='constrained')
        grid = fig.add_gridspec(1, 3, width_ratios=[.12, 8, .22], wspace=.035)
        strip, ax, color_ax = [fig.add_subplot(grid[0, i]) for i in range(3)]
        strip.imshow(np.array([to_rgba(GROUP_COLORS[group]) for group in units.group])[:, None, :],
                     aspect='auto', origin='upper', extent=[0, 1, n_units+.5, .5])
        strip.set(xticks=[], yticks=[])
        for spine in strip.spines.values():
            spine.set_visible(False)
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('#101010')
        shown = np.ma.masked_less_equal(rates, 0)
        im = ax.imshow(shown, aspect='auto', origin='upper', interpolation='nearest',
                       extent=[edges[0], edges[-1], n_units+.5, .5], cmap=cmap,
                       norm=LogNorm(vmin=limits[0], vmax=limits[1]))
        ax.axvline(0, color='white', ls='--', lw=1)
        boundaries = np.flatnonzero(units.group.to_numpy()[1:] != units.group.to_numpy()[:-1]) + 1.5
        for boundary in boundaries:
            ax.axhline(boundary, color='white', lw=.7)
        ax.set(xticks=np.arange(edges[0], edges[-1]+.5),
               xlabel='Time from go cue (s)', ylabel='Unit ID',
               yticks=np.arange(1, n_units+1), yticklabels=units.id.astype(str))
        ax.tick_params(axis='y', labelsize=8, length=2)
        bar = fig.colorbar(im, cax=color_ax)
        bar.set_label('Firing rate (Hz, log scale)')
        bar.locator = LogLocator(base=10)
        bar.formatter = FuncFormatter(lambda value, _: f'{value:g}')
        bar.update_ticks()
        handles = [Patch(color=color, label=f'{group} (n={int(units.group.eq(group).sum())})')
                   for group, color in GROUP_COLORS.items() if units.group.eq(group).any()]
        handles.append(Patch(color='#101010', label='0 Hz'))
        ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.01),
                  ncol=min(len(handles), 5), frameon=False, fontsize=9)
        fig.suptitle(f'{title} · {n_units} units · {summary["included_trials"]} trials', fontsize=15)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def run(cfg):
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    low, high = map(float, cfg.window_s)
    count = round((high-low)/float(cfg.bin_size_s))
    if count <= 0 or not np.isclose(count*cfg.bin_size_s, high-low):
        raise ValueError('Window must contain a positive integer number of bins')
    edges = np.linspace(low, high, count+1)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    panels = []
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            panel = extract_session(recording, cfg, edges)
        panels.append(panel)
        print(f'{path.stem}: {len(panel[0])} units, {panel[2]["included_trials"]} trials', flush=True)
    positive = np.concatenate([rates[rates > 0] for _, rates, _ in panels])
    if not len(positive):
        raise ValueError('No positive firing rates available for the heatmaps')
    limits = [float(10**np.floor(np.log10(positive.min()))),
              float(10**np.ceil(np.log10(positive.max())))]
    if limits[1] <= limits[0]:
        limits[1] = limits[0]*10
    tables, summaries = [], []
    centers = (edges[:-1]+edges[1:])/2
    fields = ['global_unit_id', 'recording_file', 'id', 'plot_row', 'group', 'decoder_label',
              'default_qc_behavior', 'drift_ptp', 'psth_mean_hz']
    for units, rates, summary in panels:
        figure = output/f'{summary["recording"]}_go_cue_psth.png'
        draw_session(units, rates, summary, edges, limits, figure)
        summary['figure'] = str(figure)
        summaries.append(summary)
        if len(units):
            table = pd.concat([units[fields].reset_index(drop=True),
                               pd.DataFrame(rates, columns=[f'{time:+.3f}s_hz' for time in centers])], axis=1)
            tables.append(table)
    pd.concat(tables, ignore_index=True).to_csv(output/'unit_psth_hz.csv', index=False)
    pd.DataFrame(summaries).to_csv(output/'session_summary.csv', index=False)
    cfg['resolved_color_limits_hz'] = limits
    OmegaConf.save(cfg, output/'config.yaml')
    print(f'Shared log scale: {limits[0]:g}–{limits[1]:g} Hz; black = zero.')
