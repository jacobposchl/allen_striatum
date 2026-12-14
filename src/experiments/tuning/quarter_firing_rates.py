"""Within-session variance of four equal-time quarter firing rates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters


def collect_rates(cfg):
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise ValueError(f'No recordings found in {cfg.recording_root}')
    frames, quarter_rows, audits = [], [], []
    for path in paths:
        with Recording(path) as recording:
            all_units, selected = selected_units(
                recording, regions=list(cfg.regions), unit_filters=cfg.unit_filters)
            requested = recording.intervals(cfg.domain)
            if not len(requested):
                raise ValueError(f'No {cfg.domain} intervals in {path.name}')
            edges = np.linspace(requested[0, 0], requested[-1, 1], cfg.quarters + 1)
            domain = intersect(requested, recording._interval('spikes/domain'))
            quarters = [intersect(domain, [[a, b]]) for a, b in zip(edges[:-1], edges[1:])]
            exposure = np.array([np.diff(part, axis=1).sum() for part in quarters])
            if np.any(exposure <= 0):
                raise ValueError(f'A quarter has no recorded exposure in {path.name}')
            np.testing.assert_allclose(exposure.sum(), np.diff(domain, axis=1).sum())
            counts = np.zeros((len(selected), cfg.quarters), dtype=np.int64)
            for i, row in enumerate(selected.source_unit_row):
                spikes = recording.spikes(int(row), start=edges[0], end=edges[-1])
                for j, intervals in enumerate(quarters):
                    boundaries = np.searchsorted(spikes, intervals, side='left')
                    counts[i, j] = np.diff(boundaries, axis=1).sum()
            # Check indexed per-unit counts against the global spike stream.
            totals = recording.spike_counts(domain)[selected.source_unit_row.to_numpy(int)]
            np.testing.assert_array_equal(counts.sum(axis=1), totals)
            rates = counts / exposure
            metadata = ['global_unit_id', 'source_unit_row', 'animal', 'session',
                        'ccf_acronym', 'label', 'decoder_label']
            frame = selected[metadata].rename(columns={'ccf_acronym': 'region'}).copy()
            frame['recording'] = path.stem
            for j in range(cfg.quarters):
                frame[f'q{j+1}_spike_count'] = counts[:, j]
                frame[f'q{j+1}_rate_hz'] = rates[:, j]
            frame['session_rate_hz'] = totals / exposure.sum()
            frame['quarter_mean_hz'] = rates.mean(axis=1)
            frame['quarter_variance_hz2'] = rates.var(axis=1, ddof=cfg.variance_ddof)
            frame['quarter_sd_hz'] = np.sqrt(frame.quarter_variance_hz2)
            frame['quarter_cv'] = np.divide(
                frame.quarter_sd_hz, frame.quarter_mean_hz,
                out=np.full(len(frame), np.nan), where=frame.quarter_mean_hz.to_numpy() > 0)
            frames.append(frame)
            for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                quarter_rows.append(dict(recording=path.stem, quarter=j+1,
                                         start_s=a, end_s=b, duration_s=b-a,
                                         recorded_exposure_s=exposure[j]))
            audits.append(dict(recording=path.stem, source_identity=recording.identity,
                               source_units=len(all_units),
                               quality_eligible=int(all_units.passes_unit_filters.sum()),
                               selected_units=len(selected),
                               exposure_s=exposure.sum()))
            print(f'{path.stem}: {len(selected)} units, '
                  f'{exposure.min()/60:.2f}–{exposure.max()/60:.2f} minutes per quarter', flush=True)
    data = pd.concat(frames, ignore_index=True)
    if data.empty or data.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty, unique unit/session identities')
    return data, pd.DataFrame(quarter_rows), pd.DataFrame(audits)


def draw_overview(data, cfg, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(cfg.figure.width, cfg.figure.height), layout='compressed')
    colors = {'CP': '#b58b25', 'ACB': '#467ba1'}
    active = data.loc[data.quarter_mean_hz > 0].sort_values('quarter_cv')
    values = active[[f'q{q}_rate_hz' for q in range(1, 5)]].to_numpy()
    relative = values / active.quarter_mean_hz.to_numpy()[:, None]
    ax = axes[0, 0]
    if len(active):
        mesh = ax.imshow(relative, aspect='auto', interpolation='nearest',
                         cmap='viridis', vmin=0, vmax=4, extent=(.5, 4.5, len(active)+.5, .5))
        fig.colorbar(mesh, ax=ax, label='Quarter FR / mean of four quarters', pad=.02)
    ax.set(title='A  All units, sorted by increasing CV', xlabel='Session quarter',
           ylabel='Unit rank', xticks=[1, 2, 3, 4])
    for region, group in data.groupby('region'):
        color = colors.get(region, '#555555')
        axes[0, 1].scatter(group.quarter_mean_hz, group.quarter_variance_hz2,
                           s=15, alpha=.6, linewidths=0, color=color,
                           label=f'{region} (n = {len(group)})')
        cv = np.sort(group.quarter_cv.dropna().to_numpy())
        if len(cv):
            axes[1, 0].step(cv, np.arange(1, len(cv)+1)/len(cv), where='post',
                            color=color, linewidth=2, label=region)
    axes[0, 1].set(xscale='symlog', yscale='symlog',
                   xlabel='Mean quarter FR (Hz)', ylabel='Variance across quarters (Hz²)',
                   title='B  Absolute firing-rate variance')
    axes[0, 1].set_xscale('symlog', linthresh=.01)
    axes[0, 1].set_yscale('symlog', linthresh=.001)
    axes[0, 1].legend(frameon=False)
    axes[1, 0].set(xlabel='Quarter CV (SD / mean)', ylabel='Fraction of units ≤ CV',
                   title='C  Relative firing-rate variability', ylim=(0, 1.02), xlim=(0, None))
    axes[1, 0].legend(frameon=False)
    groups = sorted(data.groupby('recording'), key=lambda item: (str(item[1].session.iloc[0]), item[0]))
    boxes, labels = [], []
    for _, group in groups:
        boxes.append(group.quarter_cv.dropna().to_numpy())
        row = group.iloc[0]
        labels.append(f'{str(row.session)[:10]} · {row.animal} (n={len(group)})')
    axes[1, 1].boxplot(boxes, orientation='horizontal', tick_labels=labels, widths=.6,
                       showfliers=True, flierprops={'markersize': 3, 'alpha': .45},
                       medianprops={'color': '#305e8c', 'linewidth': 1.8})
    axes[1, 1].invert_yaxis()
    axes[1, 1].set(xlabel='Quarter CV (SD / mean)', title='D  Variability by recording', xlim=(0, None))
    axes[1, 1].tick_params(axis='y', labelsize=8)
    for ax in axes.flat:
        ax.spines[['left', 'bottom']].set_color('#aeb5bd')
    fig.suptitle(f'Firing-rate variability across behavior quarters · {len(data):,} CP/ACB units', fontsize=17)
    fig.savefig(path, dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def run(cfg):
    require_compute()
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    if cfg.quarters != 4 or cfg.variance_ddof != 0:
        raise ValueError('This analysis describes four quarter rates using population variance (ddof=0)')
    data, quarters, audit = collect_rates(cfg)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output/'config.yaml')
    data.to_csv(output/'unit_quarter_firing_rates.csv', index=False)
    quarters.to_csv(output/'session_quarters.csv', index=False)
    audit.to_csv(output/'selection_audit.csv', index=False)
    summary = data.groupby(['recording', 'animal', 'session']).agg(
        units=('global_unit_id', 'size'), median_rate_hz=('session_rate_hz', 'median'),
        median_variance_hz2=('quarter_variance_hz2', 'median'),
        median_sd_hz=('quarter_sd_hz', 'median'), median_cv=('quarter_cv', 'median'))
    summary.to_csv(output/'session_summary.csv')
    draw_overview(data, cfg, output/'quarter_firing_rate_variability.png')
    print(data[['session_rate_hz', 'quarter_variance_hz2', 'quarter_sd_hz', 'quarter_cv']]
          .describe(percentiles=[.25, .5, .75, .9, .95]).round(4).to_string())
    print(f'Saved {len(data)} units to {output}', flush=True)
