"""Window-aligned speed colors and descriptive original-space associations."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import SplineTransformer

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording


def window_speed(times, velocity, starts, stops, minimum_coverage):
    """Average absolute native velocity in half-open windows; missing stays missing."""
    if len(times) != len(velocity) or np.any(np.diff(times) <= 0):
        raise ValueError('Expected one-dimensional speed with increasing timestamps')
    dt = np.median(np.diff(times))
    if not np.allclose(np.diff(times), dt, atol=1e-6, rtol=1e-4):
        raise ValueError('Sample-mean averaging requires regular speed sampling')
    valid = np.isfinite(velocity)
    count = np.r_[0, np.cumsum(valid)]
    total = np.r_[0, np.cumsum(np.where(valid, np.abs(velocity), 0))]
    left, right = np.searchsorted(times, starts), np.searchsorted(times, stops)
    n = count[right] - count[left]
    coverage = n * dt / (np.asarray(stops) - np.asarray(starts))
    means = np.divide(total[right] - total[left], n, out=np.full(len(n), np.nan), where=n > 0)
    means[coverage < minimum_coverage] = np.nan
    return means, coverage


def partial_rank(x, y, controls):
    """Correlation of rank residuals after the specified descriptive adjustment."""
    design = np.column_stack([np.ones(len(x)), controls])
    ranked = np.column_stack([rankdata(x), rankdata(y)])
    residual = ranked - design @ np.linalg.lstsq(design, ranked, rcond=None)[0]
    return np.corrcoef(residual.T)[0, 1]


def run(cfg):
    require_compute()
    source, continuous, output = Path(cfg.source), Path(cfg.continuous_source), Path(cfg.output)
    saved = OmegaConf.load(source / 'config.yaml')
    continuous_saved = OmegaConf.load(continuous / 'config.yaml')
    for key in ['checkpoint_sha256', 'source_identity']:
        if saved[key] != continuous_saved[key]:
            raise ValueError(f'Continuous and trial provenance differ: {key}')
    trials = pd.read_csv(source / 'geometry_diagnostics/trial_metadata.csv')
    windows = pd.read_csv(continuous / 'coordinates.csv')
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Recording source changed')
        times, velocity = recording.signal('speed', domain='behavior')
        times -= float(recording.info['clock']['origin_s'])
        velocity = np.asarray(velocity).reshape(-1)
    for name, start, stop in [
        ('pre', trials.window_start_s, trials.goCue_start_time),
        ('post', trials.goCue_start_time, trials.window_stop_s),
        ('combined', trials.window_start_s, trials.window_stop_s),
    ]:
        trials[f'{name}_speed_cm_s'], trials[f'{name}_speed_coverage'] = window_speed(
            times, velocity, start, stop, cfg.minimum_coverage)
    windows['speed_cm_s'], windows['speed_coverage'] = window_speed(
        times, velocity, windows.context_start_s, windows.time_s, cfg.minimum_coverage)
    with np.load(source / 'geometry_diagnostics/cache/projections.npz') as data:
        projections = {name: data[name] for name in data.files}
    states = np.load(continuous / 'cache/dynamic_latents.npy', mmap_mode='r')
    model = PCA(n_components=4).fit(states[::10])
    continuous_pcs = model.transform(states)
    # These are descriptive adjustments, not held-out readouts or causal effects.
    time_basis = SplineTransformer(n_knots=cfg.time_spline_knots, knots='uniform', degree=3,
                                  include_bias=False).fit_transform(trials[['goCue_start_time']])
    associations, summaries = [], []
    for name in ['pre', 'post', 'combined']:
        speed = trials[f'{name}_speed_cm_s'].to_numpy()
        rate = trials['population_rate_hz' if name == 'combined' else f'{name}_cue_rate_hz'].to_numpy()
        valid = np.isfinite(speed)
        if valid.sum() < 10:
            raise ValueError(f'Insufficient speed coverage: {name}')
        rate_rank = rankdata(rate[valid])[:, None]
        controls = dict(none=None, time_spline=time_basis[valid], firing_rate_rank=rate_rank,
                        time_and_firing_rate=np.column_stack([time_basis[valid], rate_rank]))
        for j in range(4):
            values = projections[f'pca_{name}'][valid, j]
            for adjustment, design in controls.items():
                rho = (spearmanr(speed[valid], values).statistic if design is None
                       else partial_rank(speed[valid], values, design))
                associations.append(dict(representation=name, variable=f'PC{j+1}', adjustment=adjustment,
                                         n=int(valid.sum()), correlation=rho))
        for variable, values in [('firing_rate', rate), ('recording_time', trials.goCue_start_time.to_numpy())]:
            associations.append(dict(representation=name, variable=variable, adjustment='none',
                                     n=int(valid.sum()), correlation=spearmanr(speed[valid], values[valid]).statistic))
        summaries.append(dict(representation=name, n=int(valid.sum()), median_cm_s=np.nanmedian(speed),
                              p90_cm_s=np.nanquantile(speed, .9), max_cm_s=np.nanmax(speed),
                              fraction_below_01_cm_s=np.mean(speed[valid] < .1)))
    # Avoid counting ten overlapping continuous contexts per second as independent observations.
    rows = np.arange(0, len(windows), 10)
    rows = rows[np.isfinite(windows.speed_cm_s.to_numpy()[rows])]
    for j in range(4):
        associations.append(dict(representation='continuous_nonoverlapping', variable=f'PC{j+1}',
                                 adjustment='none', n=len(rows),
                                 correlation=spearmanr(windows.speed_cm_s.to_numpy()[rows], continuous_pcs[rows, j]).statistic))
    output.mkdir(parents=True, exist_ok=False)
    trials.to_csv(output / 'trial_coordinates.csv', index=False)
    windows.to_csv(output / 'continuous_coordinates.csv', index=False)
    pd.DataFrame(associations).to_csv(output / 'associations.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'speed_summary.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_identity=saved.source_identity,
                    feature_sha256=sha256(source / 'trial_features.npz'),
                    coordinates_sha256=sha256(source / 'coordinates.csv'),
                    continuous_coordinates_sha256=sha256(continuous / 'coordinates.csv'),
                    speed='Mean absolute native velocity, cm/s, in exact half-open latent context windows; no extra smoothing or imputation.',
                    adjustment=f'Rank residual correlations with cubic spline of recording time ({cfg.time_spline_knots} uniformly spaced knots) and/or matching-window firing-rate rank. Descriptive in-sample associations, not unique encoding or causation.',
                    inference='No independent-window significance tests; samples are temporally dependent. No UMAP refit.',
                    continuous_valid_windows=int(windows.speed_cm_s.notna().sum()))
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    plot(trials, windows, projections, continuous_pcs, model, cfg, output)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(associations).query("variable == 'PC1' or variable == 'firing_rate'").to_string(index=False))
    print(f'Saved running geometry: {output}', flush=True)


def plot(trials, windows, projections, continuous_pcs, model, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    names = ['pre', 'post', 'combined']
    titles = ['Pre-cue: −1 to 0 s', 'Post-cue: 0 to +1 s', 'Full trial point: −1 to +1 s']
    maximum = max(trials[f'{name}_speed_cm_s'].max() for name in names)
    norm = SymLogNorm(linthresh=cfg.color_linear_threshold_cm_s, vmin=0, vmax=maximum, base=10)
    order = np.random.default_rng(cfg.seed).permutation(len(trials))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for j, (name, title) in enumerate(zip(names, titles)):
        speed = trials[f'{name}_speed_cm_s'].to_numpy()
        for row, coords in enumerate([trials[['umap_1', 'umap_2']].to_numpy(), projections[f'pca_{name}'][:, :2]]):
            ax = axes[row, j]
            im = ax.scatter(coords[order, 0], coords[order, 1], c=speed[order], cmap='viridis', norm=norm,
                            s=18, alpha=.9, linewidths=0, plotnonfinite=True)
            ax.set(title=title if row == 0 else f'{name.capitalize()} states · linear PCA',
                   xlabel='UMAP 1' if row == 0 else 'PC1', ylabel='UMAP 2' if row == 0 else 'PC2', aspect='equal')
            ax.spines[['top', 'right']].set_visible(False)
    colorbar = fig.colorbar(im, ax=axes, shrink=.7, pad=.02)
    colorbar.set_ticks([0, .1, .5, 1, 3, 5], labels=['0', '0.1', '0.5', '1', '3', '5'])
    colorbar.set_label('Mean running speed (cm/s) · linear 0–0.1, logarithmic above')
    fig.suptitle('December 10 · running speed and latent geometry\n'
                 'Top: identical saved 64D trial UMAP in all panels; bottom: original-space PCA', fontsize=15)
    fig.savefig(output / 'trial_running_geometry.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    order = np.random.default_rng(cfg.seed).permutation(len(windows))
    norm = SymLogNorm(linthresh=cfg.color_linear_threshold_cm_s, vmin=0, vmax=windows.speed_cm_s.max(), base=10)
    for ax, coords, title, labels in zip(axes,
        [windows[['umap_1', 'umap_2']].to_numpy(), continuous_pcs],
        ['Saved continuous UMAP', f'Linear PCA · first two PCs: {model.explained_variance_ratio_[:2].sum():.1%}'],
        [('UMAP 1', 'UMAP 2'), ('PC1', 'PC2')]):
        im = ax.scatter(coords[order, 0], coords[order, 1], c=windows.speed_cm_s.to_numpy()[order],
                        cmap='viridis', norm=norm, s=2, alpha=.7, linewidths=0, plotnonfinite=True)
        ax.set(title=title, xlabel=labels[0], ylabel=labels[1], aspect='equal')
        ax.spines[['top', 'right']].set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=.7)
    cb.set_ticks([0, .1, .5, 1, 3, 5, 7], labels=['0', '0.1', '0.5', '1', '3', '5', '7'])
    cb.set_label('Mean speed in preceding 1 s (cm/s)\nLinear 0–0.1, logarithmic above')
    fig.suptitle('December 10 · continuous 32D states colored by running speed\n'
                 'One-second contexts every 100 ms; existing coordinates unchanged', fontsize=14)
    fig.savefig(output / 'continuous_running_geometry.png', dpi=180, facecolor='white')
    plt.close(fig)
