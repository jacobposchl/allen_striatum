"""Per-unit mean rates over fully observed, equally weighted pre-cue windows."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import norm

from src.data.intervals import intersect
from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters


def collect_rates(cfg):
    rows, support = [], []
    window = np.asarray(cfg.window_s, dtype=float)
    if window.shape != (2,) or not np.isfinite(window).all() or not window[0] < window[1] <= 0:
        raise ValueError('Expected an increasing, finite pre-cue window')
    duration = float(window[1] - window[0])
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, units = selected_units(recording, unit_filters=cfg.unit_filters)
            units = units.loc[units.label.isin(['D1', 'D2'])]
            if units.empty:
                continue
            cues = recording.trials.goCue_start_time.to_numpy(float)
            windows = cues[:, None] + window
            exposure = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
            covered = np.zeros(len(cues), dtype=bool)
            for low, high in exposure:
                covered |= (windows[:, 0] >= low) & (cues < high)
            covered &= np.isfinite(cues)
            windows = windows[covered]
            if not len(windows):
                raise ValueError(f'No fully covered pre-cue windows: {path.name}')
            if len(np.unique(cues[covered])) != len(windows):
                raise ValueError(f'Duplicate go cues: {path.name}')
            for unit in units.itertuples():
                spikes = recording.spikes(int(unit.source_unit_row))
                if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
                    raise ValueError(f'Invalid spike times: {unit.global_unit_id}')
                # Half-open windows; overlapping trial windows retain equal trial weight.
                counts = np.diff(np.searchsorted(spikes, windows, side='left'), axis=1).ravel()
                rows.append(dict(global_unit_id=unit.global_unit_id, recording=path.stem,
                                 animal=unit.animal, session=unit.session, unit_id=unit.id,
                                 region=unit.ccf_acronym, label=unit.label,
                                 n_trials=len(windows), spike_count=int(counts.sum()),
                                 exposure_s=len(windows) * duration,
                                 mean_rate_hz=float(counts.mean() / duration)))
            support.append(dict(recording=path.stem, source_identity=recording.identity,
                                units=len(units), total_trials=len(cues),
                                included_trials=len(windows), excluded_trials=int((~covered).sum())))
            print(f'{path.stem}: {len(units)} units, {len(windows)} trials', flush=True)
    data = pd.DataFrame(rows)
    if data.empty or data.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty, unique units')
    return data, pd.DataFrame(support)


def draw_distribution(data, cfg, path):
    rates = data.mean_rate_hz.to_numpy(float)
    if not len(rates) or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError('Expected finite, nonnegative firing rates')
    bandwidth = float(cfg.density_bandwidth_hz)
    tick_spacing = float(cfg.rate_tick_spacing_hz)
    if not np.isfinite([bandwidth, tick_spacing]).all() or min(bandwidth, tick_spacing) <= 0:
        raise ValueError('Density bandwidth and tick spacing must be positive')
    high = np.ceil((rates.max() + 4 * bandwidth) / tick_spacing) * tick_spacing
    grid = np.linspace(0, high, 2000)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(6.2, 4), layout='constrained')
    for label, color in zip(['D1', 'D2'], ['#d17b31', '#347eb8']):
        values = data.loc[data.label.eq(label), 'mean_rate_hz'].to_numpy()
        if not len(values):
            continue
        # Reflection at zero preserves density on the nonnegative rate domain.
        density = (norm.pdf((grid[:, None] - values) / bandwidth)
                   + norm.pdf((grid[:, None] + values) / bandwidth)).mean(axis=1) / bandwidth
        area = np.sum((density[1:] + density[:-1]) * np.diff(grid) / 2)
        np.testing.assert_allclose(area, 1, atol=1e-4)
        ax.fill_between(grid, density, color=color, alpha=.15)
        ax.plot(grid, density, color=color, linewidth=2,
                label=f'{label} (n = {len(values)})')
    ax.xaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.xaxis.set_minor_locator(MultipleLocator(tick_spacing / 2))
    ax.set(xlabel='Mean firing rate (Hz)', ylabel='Density (per Hz)',
           xlim=(0, high), ylim=(0, None))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e5e5e5', linewidth=.6)
    ax.legend(frameon=False)
    ax.set_title(f'{cfg.window_s[0]:g} to {cfg.window_s[1]:g} s before go cue', fontsize=13)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(cfg):
    require_compute()
    if cfg.trial_selection != 'all_go_cues_with_complete_behavior_and_spike_coverage':
        raise ValueError('Unsupported trial selection')
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    data, support = collect_rates(cfg)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    draw_distribution(data, cfg, output / 'precue_firing_distribution.png')
    data.to_csv(output / 'unit_rates.csv', index=False)
    support.to_csv(output / 'session_support.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(data.groupby('label').agg(units=('mean_rate_hz', 'size'),
                                   median_hz=('mean_rate_hz', 'median'),
                                   zero_rate_units=('mean_rate_hz', lambda x: int(x.eq(0).sum()))).to_string())
