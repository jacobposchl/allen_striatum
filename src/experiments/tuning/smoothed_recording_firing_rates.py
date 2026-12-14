"""Fine-bin firing rates averaged over centered windows before optotagging."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.recording import Recording
from src.data.dataset import select_units
from src.experiments.tuning.recording_firing_rate_coordinates import COORDINATES, plot_panels


def smooth_session(source, units, cfg):
    step = float(cfg.fine_bin_seconds)
    half_window = float(cfg.smoothing_minutes) * 30
    display_step = float(cfg.display_step_seconds)
    if min(step, half_window, display_step) <= 0:
        raise ValueError('Binning and smoothing intervals must be positive.')
    with Recording(source) as recording:
        origin = recording.intervals('full')[0, 0]
        onset = recording.opto_start
        if onset is None:
            raise ValueError('Optotagging onset must be established.')
        domain = intersect(recording.intervals('pre_opto'), recording._interval('spikes/domain'))
        domain = intersect(domain, [[origin, onset]])
        start, stop = domain[0, 0], domain[-1, 1]
        edges = np.r_[np.arange(start, stop, step), stop]
        display_edges = np.r_[np.arange(start, stop, display_step), stop]
        centers = .5 * (display_edges[:-1] + display_edges[1:])
        left, right = np.maximum(start, centers - half_window), np.minimum(stop, centers + half_window)
        exposure = np.zeros(len(edges) - 1)
        for low, high in domain:
            exposure += np.maximum(0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low))
        cumulative_exposure = np.r_[0, np.cumsum(exposure)]
        window_exposure = np.interp(right, edges, cumulative_exposure) - np.interp(left, edges, cumulative_exposure)
        np.testing.assert_allclose(exposure.sum(), np.diff(domain, axis=1).sum())
        source_rows = pd.Index(recording.units.id).get_indexer(units.id)
        if (source_rows < 0).any():
            raise ValueError('A requested neuron is missing from the recording.')
        # Accumulate source spikes once; then smooth one neuron at a time.
        row_map = np.full(len(recording.units), -1, dtype=int)
        row_map[source_rows] = np.arange(len(units))
        counts = np.zeros((len(units), len(edges) - 1), dtype=np.int32)
        for low, high in domain:
            times, source_indices = recording.spike_window(low, high)
            rows = row_map[source_indices]
            selected = rows >= 0
            bins = np.searchsorted(edges, times[selected], side='right') - 1
            np.add.at(counts, (rows[selected], bins), 1)
        np.testing.assert_array_equal(counts.sum(1), recording.spike_counts(domain)[source_rows])
        np.testing.assert_allclose(counts.sum(1) / exposure.sum(), units.pre_opto_mean_rate_hz, rtol=1e-10)
    rates = np.empty((len(units), len(centers)))
    for row in range(len(units)):
        # Integrating counts/exposure averages rates before the logarithmic color transform.
        cumulative_counts = np.r_[0., np.cumsum(counts[row], dtype=float)]
        window_counts = np.interp(right, edges, cumulative_counts) - np.interp(left, edges, cumulative_counts)
        rates[row] = np.divide(window_counts, window_exposure, out=np.full(len(centers), np.nan),
                               where=window_exposure > 0)
    # Independently verify edge and interior averages from bin overlaps.
    for column in np.unique([0, len(centers) // 2, len(centers) - 1]):
        overlaps = np.maximum(0, np.minimum(edges[1:], right[column]) - np.maximum(edges[:-1], left[column]))
        fractions = overlaps / np.diff(edges)
        expected = (counts[[0, len(units) - 1]] @ fractions) / (exposure @ fractions)
        np.testing.assert_allclose(rates[[0, len(units) - 1], column], expected, atol=1e-8)
    if not (right <= onset).all() or np.nanmin(rates) < 0:
        raise ValueError('Invalid smoothed rate or post-optotagging exposure.')
    return dict(date=units.session.iloc[0], units=units, rates=rates,
                edges=(display_edges - origin) / 60, opto=np.nan)


def run(cfg):
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(Path(cfg.source_results) / 'neuron_rate_changes_and_stability.csv')
    coverage = pd.read_csv(Path(cfg.firing_rate_results) / 'recording_coverage.csv').set_index('recording_id')
    panels = []
    for session, group in units.groupby('session', sort=True):
        source = coverage.loc[group.recording_id.iloc[0], 'source']
        with Recording(source) as recording:
            selected = select_units(recording.units, {
                'regions': cfg.get('regions'), 'sorting': cfg.get('sorting', ['sua', 'mua']),
                'qc': cfg.get('qc', 'none'),
            })
        if not set(selected.id).issubset(set(group.id)):
            raise ValueError(f'{session}: selected neurons are absent from the source rate table.')
        group = group.loc[group.id.isin(selected.id)].copy()
        if group.empty:
            print(f'{session}: no neurons pass the requested region, sorting, and QC filters.', flush=True)
            continue
        group['default_qc'] = selected.set_index('id').default_qc.reindex(group.id).to_numpy()
        group = group.sort_values('plot_row').reset_index(drop=True)
        if cfg.get('row_order') == 'drift_ptp':
            group['drift_ptp'] = group.drift_ptp.replace([np.inf, -np.inf], np.nan)
            group = group.sort_values(['drift_ptp', 'plot_row'], ascending=[False, True],
                                      na_position='last').reset_index(drop=True)
            valid = group.drift_ptp.dropna().to_numpy()
            if np.any(np.diff(valid) > 0) or not group.drift_ptp.iloc[len(valid):].isna().all():
                raise ValueError('Invalid drift-PTP ordering.')
            order = group[['id', 'ccf_acronym', 'decoder_label', 'default_qc', 'drift_ptp', 'plot_row']].rename(columns={'plot_row': 'previous_plot_row'})
            order.insert(0, 'plot_row', np.arange(1, len(group) + 1))
            order.to_csv(output / f'{session}_neuron_order.csv', index=False)
        panel = smooth_session(source, group, cfg)
        panels.append(panel)
        print(f'{session}: {len(group)} neurons; 200-ms counts and centered averages verified.', flush=True)
    if not panels:
        raise ValueError('No neurons pass the requested filters in any session.')
    norms = {}
    for field, *_ in COORDINATES:
        values = units[field].to_numpy(float) / 1000
        norms[field] = Normalize(np.floor(np.nanmin(values) * 10) / 10, np.ceil(np.nanmax(values) * 10) / 10)
    plot_panels(panels, norms, cfg, output / 'pre_opto_smoothed_firing_rates.png')
    if cfg.get('individual_figures', True):
        for panel in panels:
            plot_panels([panel], norms, cfg, output / f'{panel["date"]}_smoothed_firing_rates.png')
    OmegaConf.save(cfg, output / 'config.yaml')
    return panels, norms


def run_filter_comparison(cfg):
    """Compare QC and unit-type filters using identical rates and session color limits."""
    output = Path(cfg.output)
    base = OmegaConf.merge(cfg, {
        'output': str(output / 'qc_off_sua_mua'), 'qc': 'none',
        'sorting': ['sua', 'mua'], 'regions': ['CP', 'ACB'],
        'individual_figures': False, 'comparison_label': 'QC off · SUA + MUA',
    })
    panels, norms = run(base)
    limits = {p['date']: max(float(np.nanpercentile(p['rates'], cfg.rate_upper_percentile)),
                             float(cfg.rate_log_offset_hz)) for p in panels}
    counts = []
    for qc, sorting, folder, label in [
        ('none', ['sua', 'mua'], 'qc_off_sua_mua', 'QC off · SUA + MUA'),
        ('default', ['sua', 'mua'], 'qc_on_sua_mua', 'QC on · SUA + MUA'),
        ('none', ['sua'], 'qc_off_sua', 'QC off · SUA only'),
        ('default', ['sua'], 'qc_on_sua', 'QC on · SUA only'),
    ]:
        destination = output / folder
        destination.mkdir(parents=True, exist_ok=True)
        variant = OmegaConf.merge(base, {'output': str(destination), 'qc': qc,
            'sorting': sorting, 'comparison_label': label, 'session_rate_limits': limits})
        selected_panels = []
        for panel in panels:
            units = panel['units']
            keep = units.decoder_label.isin(sorting)
            if qc == 'default':
                keep &= units.default_qc.eq(True).fillna(False)
            selected = units.loc[keep].reset_index(drop=True)
            if selected.empty:
                raise ValueError(f'{panel["date"]}: empty population for {label}.')
            assert selected.ccf_acronym.isin(['CP', 'ACB']).all()
            selected_panels.append(dict(panel, units=selected, rates=panel['rates'][keep.to_numpy()]))
            order = selected[['id', 'ccf_acronym', 'decoder_label', 'default_qc', 'drift_ptp']].copy()
            order.insert(0, 'plot_row', np.arange(1, len(order) + 1))
            order.to_csv(destination / f'{panel["date"]}_neuron_order.csv', index=False)
            counts.append(dict(session=panel['date'], qc=qc, sorting='+'.join(sorting),
                               neurons=len(selected), with_drift=int(selected.drift_ptp.notna().sum())))
        plot_panels(selected_panels, norms, variant, destination / 'pre_opto_smoothed_firing_rates.png')
        OmegaConf.save(variant, destination / 'config.yaml')
    pd.DataFrame(counts).to_csv(output / 'neuron_counts.csv', index=False)
