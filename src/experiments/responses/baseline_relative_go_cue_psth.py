"""Baseline subtraction using verified, matching all-trial and condition PSTHs."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.pooled_go_cue_psth import CONDITIONS, draw


def run(cfg):
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    source = resolve(cfg.condition_source)
    baseline_source = resolve(cfg.baseline_source)
    source_cfg = OmegaConf.load(source/'config.yaml')
    baseline_cfg = OmegaConf.load(baseline_source/'config.yaml')
    for key in ['recording_root', 'regions', 'labels', 'unit_filters', 'window_s',
                'bin_size_s', 'trial_selection']:
        if source_cfg[key] != baseline_cfg[key]:
            raise ValueError(f'Baseline and condition extraction differ: {key}')
    if source_cfg.unit_filters != cfg.unit_filters:
        raise ValueError('Source eligibility differs from current shared filters; regenerate source PSTHs')
    if cfg.normalization != 'subtract_baseline_hz' or cfg.baseline_pool != 'all_included_trials_once_per_unit':
        raise ValueError('Unsupported baseline normalization')
    units = pd.read_csv(source/'units.csv').sort_values('plot_row').reset_index(drop=True)
    pooled = pd.read_csv(baseline_source/'unit_psth_hz.csv').set_index('global_unit_id')
    conditions = pd.read_csv(source/'condition_psth_hz.csv')
    if (units.global_unit_id.duplicated().any() or pooled.index.duplicated().any()
            or set(units.global_unit_id) != set(pooled.index) or not units.ccf_dv.is_monotonic_increasing):
        raise ValueError('Unit membership or anatomical ordering mismatch')
    pooled = pooled.loc[units.global_unit_id]
    columns = np.array([name for name in pooled if name.endswith('s_hz')])
    times = np.array([float(name[:-4]) for name in columns])
    bin_size = float(source_cfg.bin_size_s)
    np.testing.assert_allclose(np.diff(times), bin_size, atol=1e-10)
    selections = []
    for window in [cfg.baseline_window_s, cfg.display_window_s]:
        low, high = map(float, window)
        mask = (times >= low) & (times < high)
        if not mask.any():
            raise ValueError('Requested window has no bins')
        np.testing.assert_allclose([times[mask][0]-bin_size/2, times[mask][-1]+bin_size/2],
                                   [low, high], atol=1e-10)
        selections.append(mask)
    baseline_mask, display_mask = selections
    baseline = pooled[columns[baseline_mask]].mean(axis=1).to_numpy()
    if not np.isfinite(baseline).all():
        raise ValueError('Missing baseline firing rate')
    units['baseline_hz'] = baseline
    tables, rates = [], []
    for outcome, side in CONDITIONS:
        table = conditions.loc[conditions.outcome.eq(outcome) & conditions.choice_side.eq(side)].sort_values('plot_row')
        np.testing.assert_array_equal(table.global_unit_id, units.global_unit_id)
        raw = table[columns[display_mask]].to_numpy(float)
        delta = raw - baseline[:, None]
        np.testing.assert_allclose(delta + baseline[:, None], raw, atol=1e-12)
        rates.append(delta)
        metadata = table[['global_unit_id', 'plot_row', 'outcome', 'choice_side',
                          'trials', 'responded_trials', 'ignore_trials']].reset_index(drop=True)
        metadata['baseline_hz'] = baseline
        tables.append(pd.concat([metadata, pd.DataFrame(delta, columns=columns[display_mask])], axis=1))
    rates = np.stack(rates)
    percentiles = list(map(float, cfg.color_percentiles))
    if len(percentiles) != 2 or not 0 <= percentiles[0] < percentiles[1] <= 100:
        raise ValueError('Invalid color percentiles')
    limits = np.percentile(rates[np.isfinite(rates)], percentiles).tolist()
    edges = np.linspace(*cfg.display_window_s, display_mask.sum()+1)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    draw(units, rates, edges, limits, output/'baseline_relative_go_cue_psth.png', baseline_relative=True)
    units.to_csv(output/'units.csv', index=False)
    pd.concat(tables, ignore_index=True).to_csv(output/'condition_delta_psth_hz.csv', index=False)
    cfg['source_extraction'] = source_cfg
    cfg['resolved_color_limits_hz'] = limits
    OmegaConf.save(cfg, output/'config.yaml')
    print(f'{len(units)} units; {baseline_mask.sum()} baseline bins; {display_mask.sum()} displayed bins; '
          f'baseline {baseline.min():.3g}–{baseline.max():.3g} Hz; color limits {limits[0]:.3g}–{limits[1]:.3g} Hz.')
