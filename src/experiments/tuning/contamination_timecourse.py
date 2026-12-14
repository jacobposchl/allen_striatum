"""Time-resolved refractory violations without smoothing or crossing recording gaps."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.io import resolve
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.tuning.unit_filter_attrition import qc_components


def interval_events(spikes, windows, threshold):
    """Assign each consecutive ISI to its second spike, within continuous coverage."""
    event_times, short = [], []
    n_spikes = 0
    for low, high in windows:
        a, b = np.searchsorted(spikes, [low, high], side='left')
        times = spikes[a:b]
        n_spikes += len(times)
        event_times.append(times[1:])
        short.append(np.diff(times) < threshold)
    times = np.concatenate(event_times) if event_times else np.empty(0)
    violations = np.concatenate(short) if short else np.empty(0, dtype=bool)
    duration = float(np.diff(windows, axis=1).sum())
    count = int(violations.sum())
    stats = dict(spikes=n_spikes, intervals=len(times), violations=count, duration_s=duration,
                 short_isi_percent=100*count/len(times) if len(times) else np.nan,
                 isi_ratio=count*duration/(2*threshold*n_spikes**2) if n_spikes else np.nan)
    return times, violations, stats


def plot_heatmap(blocks, output, threshold):
    positive = np.concatenate([b['values'][b['values'] > 0] for b in blocks])
    norm = LogNorm(vmin=min(.1, float(positive.min())), vmax=100)
    cmap = plt.get_cmap('magma').copy()
    cmap.set_under('white')
    cmap.set_bad('#d9dde2')
    total = sum(len(b['values']) for b in blocks)
    fig, ax = plt.subplots(figsize=(14, 15))
    fig.subplots_adjust(left=.20, right=.86, top=.91, bottom=.07)
    ticks, labels = [], []
    for block in blocks:
        values = block['values'].copy()
        # Log color scale: give exact zeros their own white color, not missing gray.
        values[values == 0] = norm.vmin/10
        lo, hi = block['row_start'], block['row_start']+len(values)
        mesh = ax.pcolormesh(block['edges_percent'], np.arange(lo, hi+1),
                             np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                             shading='flat', rasterized=True)
        ax.plot([block['behavior_end_percent']]*2, [lo, hi], color='#24b6df',
                lw=1.6, linestyle='--')
        ax.plot([block['opto_start_percent']]*2, [lo, hi], color='#17b169', lw=2)
        ax.axhline(hi, color='#637080', lw=.7)
        ticks.append((lo+hi)/2)
        labels.append(f"{block['animal']} · {block['date']} (n={len(values)})")
    ax.set(xlim=(0, 100), ylim=(total, 0), yticks=ticks, yticklabels=labels,
           xlabel='Recording time (%)', ylabel='Tagged units, grouped by session')
    ax.set_xticks(np.arange(0, 101, 10))
    ax.tick_params(axis='both', labelsize=10)
    ax.tick_params(axis='y', labelsize=8.5)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.set_title(f'Tagged units rejected by contamination (n = {total})',
                 fontsize=17, loc='left', pad=48)
    ax.legend(handles=[Line2D([], [], color='#24b6df', linestyle='--', label='Behavior end'),
                       Line2D([], [], color='#17b169', label='Optotagging start'),
                       Patch(facecolor='white', edgecolor='#aaa', label='0 violations'),
                       Patch(facecolor='#d9dde2', label='No measurable ISIs')],
              loc='lower left', bbox_to_anchor=(0, 1.006), ncol=4, frameon=False,
              fontsize=9, borderaxespad=0)
    row_axis = ax.secondary_yaxis('right')
    row_ticks = np.unique(np.r_[1, np.arange(50, total, 50), total])
    row_axis.set_yticks(row_ticks-.5, labels=[str(x) for x in row_ticks])
    row_axis.set_ylabel('Unit row', fontsize=11)
    color_ax = fig.add_axes([.93, .32, .015, .35])
    colorbar = fig.colorbar(mesh, cax=color_ax)
    colorbar.set_ticks([.1, .3, 1, 3, 10, 30, 100])
    colorbar.set_ticklabels(['0.1', '0.3', '1', '3', '10', '30', '100'])
    colorbar.set_label(f'ISIs < {threshold*1000:g} ms (%) · log color scale', fontsize=11)
    fig.savefig(output/'tagged_contamination_timecourse.png', dpi=220)
    plt.close(fig)


def run(cfg):
    filters = load_unit_filters(cfg.unit_filters)
    threshold, bin_seconds = float(cfg.isi_threshold_seconds), float(cfg.bin_seconds)
    if threshold <= 0 or bin_seconds <= 0:
        raise ValueError('Threshold and bin duration must be positive')
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    records, sessions, blocks = [], [], []
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            units = recording.units
            metric, failures = qc_components(units)
            keep = (unit_filter_mask(units, filters) & units.ccf_acronym.isin(cfg.regions)
                    & units.label.isin(cfg.tagged_labels) & failures['contamination'])
            chosen = units.loc[keep].sort_values('source_unit_row')
            if chosen.empty:
                continue
            full = recording.intervals('full')
            observed = intersect(full, recording._interval('spikes/domain'))
            start, end = full[0, 0], full[-1, 1]
            duration = end-start
            behavior = intersect(observed, recording.intervals('behavior'))
            opto = intersect(observed, recording.intervals('optotagging'))
            if not len(behavior) or not len(opto):
                raise ValueError(f'Missing domain bounds: {path.name}')
            domains = dict(full=observed, behavior=behavior, optotagging=opto,
                           before_opto=intersect(observed, [[start, opto[0, 0]]]))
            edges = np.r_[np.arange(start, end, bin_seconds), end]
            values = []
            row_start = len(records)
            for unit in chosen.itertuples():
                spikes = recording.spikes(int(unit.source_unit_row))
                if not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
                    raise ValueError(f'Invalid spikes: {unit.global_unit_id}')
                times, violations, full_stats = interval_events(spikes, observed, threshold)
                denominator = np.histogram(times, bins=edges)[0]
                numerator = np.histogram(times[violations], bins=edges)[0]
                if denominator.sum() != full_stats['intervals'] or numerator.sum() != full_stats['violations']:
                    raise ValueError('Binned counts do not reconcile with observed intervals')
                fraction = np.full(len(denominator), np.nan)
                np.divide(100*numerator, denominator, out=fraction, where=denominator > 0)
                values.append(fraction)
                record = dict(row=len(records)+1, global_unit_id=unit.global_unit_id,
                              recording_file=path.stem, unit_id=unit.id,
                              label=unit.label, region=unit.ccf_acronym,
                              sorting=unit.decoder_label, drift_ptp=unit.drift_ptp,
                              source_contamination_metric=metric,
                              source_contamination_value=getattr(unit, metric),
                              presence_ratio=unit.presence_ratio, amplitude_cutoff=unit.amplitude_cutoff)
                for name, windows in domains.items():
                    stats = full_stats if name == 'full' else interval_events(spikes, windows, threshold)[2]
                    record.update({name+'_'+key: value for key, value in stats.items()})
                records.append(record)
            boundary = dict(recording_file=path.stem, animal=recording.info['animal'],
                            date=path.stem.split('_')[1], row_start=row_start,
                            n_units=len(chosen), recording_start_s=start, recording_end_s=end,
                            behavior_end_s=behavior[-1, 1], opto_start_s=opto[0, 0],
                            behavior_end_percent=100*(behavior[-1, 1]-start)/duration,
                            opto_start_percent=100*(opto[0, 0]-start)/duration)
            sessions.append(boundary)
            blocks.append(dict(boundary, values=np.asarray(values), edges_percent=100*(edges-start)/duration))
            print(f'{path.stem[:23]}: {len(chosen)} units', flush=True)
    frame = pd.DataFrame(records)
    if frame.empty or frame.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty, unique unit rows')
    frame.to_csv(output/'unit_domain_metrics.csv', index=False)
    pd.DataFrame(sessions).to_csv(output/'session_boundaries.csv', index=False)
    OmegaConf.save(OmegaConf.merge(cfg, {'unit_filters': filters}), output/'config.yaml')
    plot_heatmap(blocks, output, threshold)
    has_both = (frame.behavior_intervals > 0) & (frame.optotagging_intervals > 0)
    only_opto = has_both & frame.behavior_violations.eq(0) & frame.optotagging_violations.gt(0)
    higher_opto = has_both & (frame.optotagging_short_isi_percent > frame.behavior_short_isi_percent)
    isi_source = frame.source_contamination_metric.eq('isi_violations_ratio')
    behavior_pass = isi_source & frame.behavior_isi_ratio.lt(.5)
    print(f'Total: {len(frame)}; measurable in both domains: {has_both.sum()}; '
          f'zero behavior violations but positive opto: {only_opto.sum()}; '
          f'higher short-ISI fraction in opto: {higher_opto.sum()}; '
          f'behavior ISI ratio <0.5 in ISI-source cohort: {behavior_pass.sum()}/{isi_source.sum()}')
