"""One pre-cue rate per unit, pooling eligible trials once across conditions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.session_go_cue_psth import cue_trial_windows


def run(cfg):
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.unit_filters)})
    low, high = map(float, cfg.pre_cue_window_s)
    coverage = np.asarray(cfg.cue_coverage_window_s, dtype=float)
    width = float(cfg.histogram_bin_width_hz)
    if not coverage[0] <= low < high <= 0 <= coverage[-1] or width <= 0:
        raise ValueError('Invalid pre-cue window, coverage window, or histogram bin width')
    records = []
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, units = selected_units(recording, unit_filters=cfg.unit_filters)
            units = units.loc[units.label.isin(cfg.labels)]
            if units.empty:
                continue
            trials, _ = cue_trial_windows(recording, coverage)
            if trials.empty:
                raise ValueError(f'No eligible cue windows: {path.name}')
            absolute_edges = trials.goCue_start_time.to_numpy()[:, None] + [low, high]
            for unit in units.itertuples():
                spikes = recording.spikes(int(unit.source_unit_row))
                if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
                    raise ValueError(f'Invalid spikes: {unit.global_unit_id}')
                counts = np.diff(np.searchsorted(spikes, absolute_edges, side='left'), axis=1)
                records.append(dict(
                    global_unit_id=unit.global_unit_id, recording_file=path.stem,
                    source_identity=recording.identity, id=unit.id, label=unit.label,
                    ccf_acronym=unit.ccf_acronym, decoder_label=unit.decoder_label,
                    trials=len(trials), pre_cue_spikes=int(counts.sum()),
                    average_pre_cue_rate_hz=float(counts.mean() / (high-low))))
    units = pd.DataFrame(records)
    if units.empty or units.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty, unique units')
    reference = pd.read_csv(resolve(cfg.reference_units))
    actual = units.set_index('global_unit_id').sort_index()
    expected = reference.set_index('global_unit_id').sort_index()
    for field in ['label', 'recording_file', 'decoder_label', 'ccf_acronym']:
        pd.testing.assert_series_equal(actual[field], expected[field], check_dtype=False)

    maximum = float(units.average_pre_cue_rate_hz.max())
    edges = np.arange(max(1, int(np.ceil(maximum / width))) + 1) * width
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12})
    fig, ax = plt.subplots(figsize=(cfg.figure.width, cfg.figure.height), layout='constrained')
    summaries = []
    for label in cfg.labels:
        values = units.loc[units.label.eq(label), 'average_pre_cue_rate_hz'].to_numpy()
        counts, _ = np.histogram(values, bins=edges)
        if counts.sum() != len(values):
            raise ValueError('Histogram excludes units')
        ax.stairs(counts, edges, fill=True, color=cfg.colors[label], alpha=.22)
        ax.stairs(counts, edges, color=cfg.colors[label], linewidth=2,
                  label=f'{label} (n = {len(values)})')
        summaries.append(dict(label=label, neurons=len(values),
                              mean_hz=float(values.mean()), median_hz=float(np.median(values))))
    ax.set(xlabel='Average pre-cue rate (Hz)', ylabel='Number of neurons',
           title=f'Pre-cue firing rate ({low:g} to {high:g} s)',
           xlim=(0, edges[-1]), ylim=(0, None))
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e9ecef', linewidth=.7)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    figure_path = output / 'pre_cue_rate_distributions.png'
    fig.savefig(figure_path, dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)
    units.to_csv(output / 'unit_pre_cue_rates.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / 'population_summary.csv', index=False)
    cfg['histogram_edges_hz'] = edges.tolist()
    cfg['reference_cohort_verified'] = True
    OmegaConf.save(cfg, output / 'config.yaml')
    print(summary.to_string(index=False, float_format=lambda value: f'{value:.3f}'))
    print(f'Verified {len(units)} units match the cue heatmap cohort. Saved {figure_path}')
