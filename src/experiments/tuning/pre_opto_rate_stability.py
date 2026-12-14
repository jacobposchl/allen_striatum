"""Compare pre-optotagging firing-rate changes with saved unit-quality summaries."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, pearsonr, t
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.recording import Recording
from src.experiments.tuning.recording_firing_rate_coordinates import COORDINATES, plot_panels


METRICS = ['drift_ptp', 'amplitude_cv_median', 'drift_std', 'amplitude_cv_range']


def plot_cached_rates(cfg):
    source, output = Path(cfg.source_results), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(source / 'neuron_rate_changes_and_stability.csv')
    panels = []
    for session, group in units.groupby('session', sort=True):
        group = group.sort_values('plot_row')
        table = pd.read_csv(source / f'{session}_pre_opto_rates.csv')
        identity = table.drop_duplicates('plot_row').sort_values('plot_row')
        np.testing.assert_array_equal(identity.unit_id, group.id)
        rates = table.pivot(index='plot_row', columns='bin_start_min', values='firing_rate_hz').sort_index()
        bins = table.drop_duplicates('bin_start_min').sort_values('bin_start_min')
        panels.append(dict(date=session, units=group, rates=rates.to_numpy(), opto=np.nan,
                           edges=np.r_[bins.bin_start_min, bins.bin_end_min.iloc[-1]]))
    norms = {}
    for field, *_ in COORDINATES:
        values = units[field].to_numpy(float) / 1000
        norms[field] = Normalize(np.floor(np.nanmin(values) * 10) / 10, np.ceil(np.nanmax(values) * 10) / 10)
    plot_panels(panels, norms, cfg, output / 'pre_opto_firing_rates_log_session_scales.png')
    for panel in panels:
        plot_panels([panel], norms, cfg, output / f'{panel["date"]}_firing_rates_log.png')
    OmegaConf.save(cfg, output / 'config.yaml')


def collect_recording(entry, cfg):
    cached = Path(cfg.firing_rate_results) / entry.recording_id / 'neuron_bin_firing_rates.csv'
    old = pd.read_csv(cached).drop_duplicates('plot_row').sort_values('plot_row')
    with Recording(entry.source) as recording:
        all_units = recording.units
        selected = all_units.decoder_label.isin(list(cfg.sorting)).to_numpy()
        units = all_units.loc[selected].copy()
        fields = [c[0] for c in COORDINATES]
        if not set(fields).issubset(units) or not np.isfinite(units[fields].to_numpy(float)).any():
            return None
        origin = recording.intervals('full')[0, 0]
        stop = recording.opto_start
        if stop is None or stop <= origin:
            raise ValueError(f'No established optotagging onset for {entry.recording_id}')
        domain = intersect(recording.intervals('pre_opto'), recording._interval('spikes/domain'))
        domain = intersect(domain, [[origin, stop]])
        if not len(domain):
            raise ValueError('No pre-optotagging exposure')
        start, stop = domain[0, 0], domain[-1, 1]
        endpoint = float(cfg.endpoint_minutes) * 60
        if stop - start < 2 * endpoint:
            raise ValueError('Early and late measurement windows would overlap')
        width = float(cfg.bin_minutes) * 60
        edges = np.r_[start, np.arange(origin + width, stop, width), stop]
        edges = np.unique(edges[(edges >= start) & (edges <= stop)])
        counts = np.zeros((len(units), len(edges) - 1), dtype=np.int64)
        exposure = np.zeros(len(edges) - 1)
        for j, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            intervals = intersect(domain, [[low, high]])
            exposure[j] = np.diff(intervals, axis=1).sum()
            counts[:, j] = recording.spike_counts(intervals)[selected]
        np.testing.assert_array_equal(counts.sum(1), recording.spike_counts(domain)[selected])
        for name, window in [('early', [start, start + endpoint]), ('late', [stop - endpoint, stop])]:
            intervals = intersect(domain, [window])
            seconds = np.diff(intervals, axis=1).sum()
            units[f'{name}_rate_hz'] = recording.spike_counts(intervals)[selected] / seconds
            units[f'{name}_exposure_s'] = seconds
    rates = np.divide(counts, exposure, out=np.full(counts.shape, np.nan), where=exposure > 0)
    units['pre_opto_mean_rate_hz'] = counts.sum(1) / exposure.sum()
    # Preserve ties between identical count differences despite floating-point subtraction.
    units['signed_change_hz'] = (units.late_rate_hz - units.early_rate_hz).round(12)
    units['absolute_change_hz'] = units.signed_change_hz.abs()
    denominator = .5 * (units.late_rate_hz + units.early_rate_hz)
    units['relative_change'] = units.absolute_change_hz / denominator.replace(0, np.nan)
    centers = .5 * (edges[:-1] + edges[1:]) / 60
    valid = exposure > 0
    centered = centers[valid] - np.average(centers[valid], weights=exposure[valid])
    units['pre_opto_slope_hz_per_min'] = (rates[:, valid] @ (centered * exposure[valid])) / np.sum(centered**2 * exposure[valid])
    units['absolute_fitted_change_hz'] = units.pre_opto_slope_hz_per_min.abs() * (stop - start) / 60
    if set(units.id) != set(old.id):
        raise ValueError('Cached and current unit identities differ')
    indices = pd.Index(units.id).get_indexer(old.id)
    units = units.iloc[indices].reset_index(drop=True)
    np.testing.assert_array_equal(units.id, old.id)
    units['plot_row'] = np.arange(1, len(units) + 1)
    units['session'] = entry.session[:10]
    units['recording_id'] = entry.recording_id
    units['pre_opto_start_min'] = (start - origin) / 60
    units['pre_opto_stop_min'] = (stop - origin) / 60
    units['saved_metric_interval'] = 'Undocumented in source export; not verified as pre-optotagging'
    return dict(date=entry.session[:10], recording_id=entry.recording_id, units=units,
                rates=rates[indices], counts=counts[indices], exposure=exposure,
                edges=(edges - origin) / 60, opto=np.nan)


def correlation_statistics(frame, metric, outcome, rng, repeats):
    columns = [metric, outcome, 'pre_opto_mean_rate_hz', 'decoder_label']
    data = frame[columns].replace([np.inf, -np.inf], np.nan).dropna()
    x, y = np.round(data[metric].to_numpy(float), 12), np.round(data[outcome].to_numpy(float), 12)
    if len(x) < 8 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(n=len(x), rho=np.nan, p=np.nan, ci_low=np.nan, ci_high=np.nan,
                    partial_rho=np.nan, partial_p=np.nan)
    rho, p = spearmanr(x, y)
    boot = []
    for _ in range(repeats):
        idx = rng.integers(0, len(x), len(x))
        if np.ptp(x[idx]) > 0 and np.ptp(y[idx]) > 0:
            boot.append(spearmanr(x[idx], y[idx]).statistic)
    lo, hi = np.quantile(boot, [.025, .975])
    controls = np.column_stack([np.ones(len(x)), rankdata(data.pre_opto_mean_rate_hz.round(12)),
                                data.decoder_label.eq('mua').astype(float)])
    residuals = []
    for values in [x, y]:
        ranked = rankdata(values)
        residuals.append(ranked - controls @ np.linalg.lstsq(controls, ranked, rcond=None)[0])
    partial = pearsonr(*residuals).statistic
    df = len(x) - np.linalg.matrix_rank(controls) - 1
    partial_p = 2 * t.sf(abs(partial) * np.sqrt(df / max(1 - partial**2, 1e-15)), df)
    return dict(n=len(x), rho=rho, p=p, ci_low=lo, ci_high=hi,
                partial_rho=partial, partial_p=partial_p)


def add_fdr(frame, p_column, output_column):
    p = frame[p_column].to_numpy(float)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    q = np.full(len(p), np.nan)
    q[order] = np.minimum(1, np.minimum.accumulate((p[order] * len(order) / np.arange(1, len(order) + 1))[::-1])[::-1])
    frame[output_column] = q


def plot_associations(panels, summary, cfg, path):
    fig, axes = plt.subplots(len(panels), 2, figsize=(13, 16), squeeze=False)
    fig.subplots_adjust(left=.09, right=.98, top=.90, bottom=.08, hspace=.58, wspace=.30)
    names = ['Saved drift peak-to-peak', 'Saved amplitude CV (median)']
    for row, panel in enumerate(panels):
        for col, metric in enumerate(METRICS[:2]):
            ax = axes[row, col]
            units = panel['units'].replace([np.inf, -np.inf], np.nan).dropna(subset=[metric, 'absolute_change_hz'])
            for sorting, color in [('sua', '#367d9a'), ('mua', '#d18b36')]:
                subset = units.loc[units.decoder_label.eq(sorting)]
                ax.scatter(subset[metric], subset.absolute_change_hz, s=13, alpha=.65,
                           color=color, linewidths=0, label=sorting.upper())
            stat = summary.loc[(summary.session == panel['date']) & (summary.metric == metric)].iloc[0]
            ax.set_title(f'{panel["date"]} · n={stat.n}\n'
                         f'Spearman ρ={stat.rho:.2f} · adjusted ρ={stat.partial_rho:.2f}', fontsize=11)
            ax.set(xlabel=names[col], ylabel='Absolute rate change (Hz)', xlim=(0, None), ylim=(0, None))
            if col == 0:
                ax.set_xscale('symlog', linthresh=1, linscale=.5)
                ax.set_xlabel(names[col] + ' (log axis above 1)')
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(alpha=.13)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=9)
    fig.suptitle('Firing-rate change before optotagging vs saved stability metrics', fontsize=17, y=.975)
    fig.text(.5, .945, f'Absolute difference: last {cfg.endpoint_minutes:g} minutes − first {cfg.endpoint_minutes:g} minutes',
             ha='center', fontsize=12)
    fig.text(.5, .025, 'Adjusted ρ controls mean firing rate and SUA/MUA label. Saved metric time windows are undocumented.',
             ha='center', fontsize=10)
    fig.savefig(path, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)


def run(cfg):
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    coverage = pd.read_csv(Path(cfg.firing_rate_results) / 'recording_coverage.csv')
    panels = []
    for entry in coverage.loc[coverage.status.eq('row_zscore')].itertuples():
        panel = collect_recording(entry, cfg)
        if panel is not None:
            panels.append(panel)
            print(f'{panel["date"]}: {len(panel["units"])} units; pre-opto end {panel["edges"][-1]:.2f} min', flush=True)
    if not panels:
        raise ValueError('No eligible CCF sessions')
    cfg.rate_max_hz = float(np.ceil(max(np.nanmax(p['rates']) for p in panels)))
    norms = {}
    for field, *_ in COORDINATES:
        values = np.concatenate([p['units'][field].to_numpy(float) / 1000 for p in panels])
        norms[field] = Normalize(np.floor(np.nanmin(values) * 10) / 10, np.ceil(np.nanmax(values) * 10) / 10)
    plot_panels(panels, norms, cfg, output / 'pre_opto_firing_rates_raw_hz.png')
    for panel in panels:
        plot_panels([panel], norms, cfg, output / f'{panel["date"]}_firing_rates_raw_hz.png')
        u, rates = panel['units'], panel['rates']
        table = pd.DataFrame(dict(unit_id=np.repeat(u.id.to_numpy(), rates.shape[1]),
            plot_row=np.repeat(u.plot_row.to_numpy(), rates.shape[1]),
            bin_start_min=np.tile(panel['edges'][:-1], len(u)), bin_end_min=np.tile(panel['edges'][1:], len(u)),
            exposure_s=np.tile(panel['exposure'], len(u)), spike_count=panel['counts'].ravel(),
            firing_rate_hz=rates.ravel()))
        table.to_csv(output / f'{panel["date"]}_pre_opto_rates.csv', index=False)
    all_units = pd.concat([p['units'] for p in panels], ignore_index=True)
    fields = ['recording_id', 'session', 'id', 'plot_row', 'decoder_label', 'ccf_acronym', 'label',
              'ccf_ml', 'ccf_ap', 'ccf_dv', 'pre_opto_start_min', 'pre_opto_stop_min',
              'early_rate_hz', 'late_rate_hz', 'early_exposure_s', 'late_exposure_s',
              'pre_opto_mean_rate_hz', 'signed_change_hz', 'absolute_change_hz', 'relative_change',
              'pre_opto_slope_hz_per_min', 'absolute_fitted_change_hz', *METRICS, 'saved_metric_interval']
    all_units[fields].to_csv(output / 'neuron_rate_changes_and_stability.csv', index=False)
    rng = np.random.default_rng(int(cfg.seed))
    primary, sensitivity = [], []
    for panel in panels:
        units = panel['units']
        for metric in METRICS:
            result = correlation_statistics(units, metric, 'absolute_change_hz', rng, int(cfg.bootstrap_repeats))
            record = dict(session=panel['date'], metric=metric, outcome='absolute_change_hz', sorting='all', **result)
            (primary if metric in METRICS[:2] else sensitivity).append(record)
        for outcome, group in [('absolute_fitted_change_hz', 'all'), ('relative_change', 'all'), ('absolute_change_hz', 'sua')]:
            subset = units if group == 'all' else units.loc[units.decoder_label.eq(group)]
            for metric in METRICS[:2]:
                result = correlation_statistics(subset, metric, outcome, rng, int(cfg.bootstrap_repeats))
                sensitivity.append(dict(session=panel['date'], metric=metric, outcome=outcome, sorting=group, **result))
    summary = pd.DataFrame(primary)
    add_fdr(summary, 'p', 'q_bh_10_comparisons')
    add_fdr(summary, 'partial_p', 'partial_q_bh_10_comparisons')
    summary.to_csv(output / 'primary_correlations.csv', index=False)
    secondary = pd.DataFrame(sensitivity)
    add_fdr(secondary, 'p', 'q_bh_sensitivity')
    add_fdr(secondary, 'partial_p', 'partial_q_bh_sensitivity')
    secondary.to_csv(output / 'sensitivity_correlations.csv', index=False)
    plot_associations(panels, summary, cfg, output / 'rate_change_vs_stability.png')
    cfg.saved_metric_interval = 'Undocumented; only firing rates were explicitly restricted to pre-optotagging'
    OmegaConf.save(cfg, output / 'config.yaml')
    print(summary[['session', 'metric', 'n', 'rho', 'partial_rho', 'q_bh_10_comparisons', 'partial_q_bh_10_comparisons']].round(4).to_string(index=False), flush=True)
