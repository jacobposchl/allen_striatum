"""Plot choice-window coefficients and t-statistics against anatomical position."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from omegaconf import OmegaConf

from src.data.io import resolve
from src.experiments.tuning.choice_rate_plots import TERMS, load_validated_results


def draw_anatomical_contrasts(data, statistic, colors, recording_labels, path, dpi,
                              color_by_error_reduction=False):
    """Combine regions and hemispheres; compare anatomical axes in three rows."""
    ylabel = {'beta': 'Coefficient (Hz)', 't': 'Block-robust t-statistic'}[statistic]
    coordinates = [
        ('ml_from_midline_mm', 'ML', 'Left ← ML from midline (mm) → Right'),
        ('ccf_ap_mm', 'AP', 'CCF AP (mm)'),
        ('ccf_dv_mm', 'DV', 'CCF DV (mm)'),
    ]
    shown = data.sample(frac=1, random_state=0)
    if color_by_error_reduction:
        if not shown.cv_complete.all() or not np.isfinite(shown.cv_relative_mse_gain).all():
            raise ValueError('Prediction coloring requires complete, finite held-out performance scores')
        scores = 100 * shown.cv_relative_mse_gain
        color_limit = max(10., 10 * np.ceil(scores.abs().max() / 10))
        norm = Normalize(vmin=-color_limit, vmax=color_limit)
        cmap = LinearSegmentedColormap.from_list('prediction_error_reduction',
                                                 ['#b6373f', '#bfc5cc', '#137f88'])
    with plt.rc_context({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False}):
        fig, axes = plt.subplots(3, 3, figsize=(15.6, 10), sharex='row',
                                 sharey='col', layout='constrained')
        fig.suptitle(f'CP + ACB (n = {len(shown)})', fontsize=17)
        for row, (coordinate, axis_label, xlabel) in enumerate(coordinates):
            position = shown[coordinate]
            padding = max(float(position.max() - position.min()) * .05, .05)
            xlimits = (max(0, position.min() - padding), position.max() + padding)
            if axis_label == 'ML':
                extent = float(position.abs().max()) * 1.05
                xlimits = (-extent, extent)
            for column, (term, term_title) in enumerate(TERMS):
                ax = axes[row, column]
                if color_by_error_reduction:
                    points = ax.scatter(shown[coordinate], shown[f'{term}_{statistic}'],
                                        c=scores, cmap=cmap, norm=norm, s=23,
                                        edgecolors='white', linewidths=.25, zorder=3)
                else:
                    ax.scatter(shown[coordinate], shown[f'{term}_{statistic}'],
                               c=shown.recording.map(colors), s=23, alpha=.8,
                               edgecolors='white', linewidths=.25, zorder=3)
                ax.axhline(0, color='#888888', linestyle='--', linewidth=.8)
                if axis_label == 'ML':
                    ax.axvline(0, color='#888888', linestyle='--', linewidth=.8)
                limit = max(float(data[f'{term}_{statistic}'].abs().max()) * 1.08, .1)
                ax.set(xlim=xlimits, ylim=(-limit, limit))
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
                ax.grid(alpha=.12)
                ax.set_axisbelow(True)
                if row == 0:
                    ax.set_title(term_title, fontsize=14)
                ax.set_xlabel(xlabel)
            axes[row, 0].set_ylabel(f'{axis_label}\n{ylabel}')
        if color_by_error_reduction:
            bar = fig.colorbar(points, ax=axes, fraction=.025, pad=.015, shrink=.75,
                               ticks=np.linspace(-color_limit, color_limit, 7))
            bar.set_label('Held-out squared-error reduction (%)')
            bar.outline.set_visible(False)
            bar.ax.axhline(0, color='#68727d', linewidth=.8)
        else:
            handles = [Line2D([], [], linestyle='', marker='o', markersize=5,
                              color=colors[recording], label=recording_labels[recording])
                       for recording in sorted(data.recording.unique())]
            fig.legend(handles=handles, loc='outside right center', frameon=False,
                       title='Recording (mouse · date)', title_fontsize=9,
                       fontsize=9, handletextpad=.5)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)


def run(cfg):
    if cfg.dpi <= 0:
        raise ValueError('Figure resolution must be positive')
    data, fit_cfg, cfg.unit_filters = load_validated_results(
        cfg.source_results, cfg.get('unit_filters'))
    fields = ['ccf_ml', 'ccf_ap', 'ccf_dv'] + [
        f'{term}_{statistic}' for term, _ in TERMS for statistic in ['beta', 't']]
    if not data.status.eq('fit').all() or not np.isfinite(data[fields]).all().all():
        raise ValueError('Expected finite fitted contrasts and anatomical coordinates for every neuron')
    midline = float(fit_cfg.ccf_ml_midline_um)
    expected_hemisphere = np.where(data.ccf_ml < midline, 'Left', 'Right')
    if data.ccf_ml.eq(midline).any() or not data.hemisphere.eq(expected_hemisphere).all():
        raise ValueError('Saved hemispheres disagree with the fitted midline convention')
    data = data.copy()
    data['ml_from_midline_mm'] = (data.ccf_ml - midline) / 1000
    data['ccf_ap_mm'] = data.ccf_ap / 1000
    data['ccf_dv_mm'] = data.ccf_dv / 1000
    recordings = data[['recording', 'animal', 'session']].drop_duplicates().sort_values('recording')
    labels = {row.recording: f'{row.animal} · {row.session[:10]}'
              for row in recordings.itertuples()}
    if len(set(labels.values())) != len(labels):
        labels = {row.recording: f'{row.animal} · {row.session}'
                  for row in recordings.itertuples()}
    palette = plt.get_cmap('tab20').colors
    order = list(range(0, 20, 2)) + list(range(1, 20, 2))
    if len(recordings) > len(palette):
        raise ValueError('More recordings than distinct colors in this figure palette')
    colors = {recording: palette[order[index]]
              for index, recording in enumerate(recordings.recording)}
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    suffix = '_error_reduction' if cfg.color_by_error_reduction else ''
    for statistic, filename in [('beta', 'coefficients_by_anatomy'),
                                ('t', 't_statistics_by_anatomy')]:
        path = output / f'{filename}{suffix}.png'
        draw_anatomical_contrasts(data, statistic, colors, labels, path, cfg.dpi,
                                  color_by_error_reduction=cfg.color_by_error_reduction)
        print(f'Saved {path}')
    cfg.ccf_ml_midline_um = midline
    cfg.recording_root = fit_cfg.recording_root
    for field in ['regions', 'labels', 'model', 'window', 'window_s', 'uncertainty', 'validation']:
        cfg[field] = fit_cfg[field]
    OmegaConf.save(cfg, output / 'config.yaml')
    print(data.groupby(['region', 'hemisphere']).size().rename('Neurons').to_string())
