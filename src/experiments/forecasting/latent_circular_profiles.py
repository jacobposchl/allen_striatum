"""Circular density profiles with one shared distribution-similarity ordering."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib import patheffects
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist, squareform


def circular_order(distributions):
    """Shorten a cyclic tour through dimension quantile profiles; heuristic, not exact."""
    distances = pdist(distributions, metric='euclidean') / np.sqrt(distributions.shape[1])
    matrix = squareform(distances)
    order = leaves_list(linkage(distances, method='average', optimal_ordering=True)).copy()
    initial_length = matrix[order, np.roll(order, -1)].sum()
    while True:
        best_gain, best_pair = 0.0, None
        for i in range(len(order) - 2):
            for j in range(i + 2, len(order)):
                if i == 0 and j == len(order) - 1:
                    continue
                a, b = order[i], order[i + 1]
                c, d = order[j], order[(j + 1) % len(order)]
                gain = matrix[a, b] + matrix[c, d] - matrix[a, c] - matrix[b, d]
                if gain > best_gain + 1e-12:
                    best_gain, best_pair = gain, (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        order[i + 1:j + 1] = order[i + 1:j + 1][::-1]
    # Put the least-similar neighboring pair at the visible 12 o'clock seam.
    seam = int(np.argmax(matrix[order, np.roll(order, -1)]))
    order = np.roll(order, -(seam + 1))
    assert sorted(order) == list(range(len(order)))
    assert matrix[order, np.roll(order, -1)].sum() <= initial_length + 1e-10
    return order, matrix


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    trials = pd.read_csv(source / 'coordinates.csv', dtype={'animal': str})
    x = np.load(source / 'cache/dynamic_latents.npy').astype(float)
    if x.shape != (len(trials), 64) or not np.isfinite(x).all() or trials.trial_key.duplicated().any():
        raise ValueError('Invalid paired pre/post-cue latent cache')
    sessions = sorted(trials.session.unique())
    if len(sessions) != 4:
        raise ValueError('Four sessions required for this figure')
    groups = [x[trials.session.eq(s)] for s in sessions]
    # Equal session weighting; raw quantiles retain both location and distribution shape.
    quantiles = np.linspace(0, 1, cfg.ordering_quantiles)
    profiles = np.concatenate([np.quantile(g, quantiles, axis=0).T for g in groups], axis=1)
    order, distances = circular_order(profiles)
    lower = np.floor(x.min() * 2) / 2
    upper = np.ceil(x.max() * 2) / 2
    edges = np.arange(lower, upper + cfg.radial_bin_width / 2, cfg.radial_bin_width)
    densities = []
    for group in groups:
        histogram = np.stack([np.histogram(group[:, d], bins=edges)[0] for d in order], axis=1)
        np.testing.assert_array_equal(histogram.sum(0), len(group))
        density = gaussian_filter1d(histogram.astype(float), cfg.radial_smoothing_bins,
                                    axis=0, mode='reflect')
        density *= 100 / len(group)
        np.testing.assert_allclose(density.sum(0), 100)
        densities.append(density)
    norm = PowerNorm(gamma=.5, vmin=0, vmax=max(h.max() for h in densities))
    theta_edges = np.linspace(0, 2 * np.pi, x.shape[1] + 1)
    theta = (theta_edges[:-1] + theta_edges[1:]) / 2
    hole = .50
    radii = hole + edges - lower
    labels = np.array([f'B{i + 1:02d}' for i in range(32)] +
                      [f'A{i + 1:02d}' for i in range(32)])[order]
    fig, axes = plt.subplots(2, 2, figsize=(14, 14), subplot_kw={'projection': 'polar'})
    fig.subplots_adjust(left=.065, right=.86, top=.82, bottom=.15, hspace=.36, wspace=.22)
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    rows = []
    for ax, session, group, density, color in zip(axes.flat, sessions, groups, densities, colors):
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.grid(False)
        ax.set_facecolor('#f5f5f5')
        mesh = ax.pcolormesh(theta_edges, radii, density, cmap='magma', norm=norm,
                             shading='flat', rasterized=True)
        ax.set_ylim(0, radii[-1])
        ax.set_xticks(theta, labels, fontsize=6)
        ax.tick_params(axis='x', pad=5)
        for tick, d in zip(ax.get_xticklabels(), order):
            tick.set_color('#285578' if d < 32 else '#935724')
        ticks = np.arange(lower, upper + .1, 1)
        if 0 not in ticks:
            ticks = np.sort(np.append(ticks, 0))
        ax.set_yticks(hole + ticks - lower, [f'{v:g}' for v in ticks], fontsize=8)
        ax.set_rlabel_position(45)
        ax.yaxis.grid(True, color='white', alpha=.22, linewidth=.65)
        for label in ax.get_yticklabels():
            label.set_color('white')
            label.set_path_effects([patheffects.withStroke(linewidth=2, foreground='#333333')])
        circle = np.linspace(0, 2 * np.pi, 361)
        ax.plot(circle, np.full_like(circle, hole - lower), color='#57d9dc', ls='--', lw=1.1,
                alpha=.9)
        medians = np.median(group, axis=0)[order]
        ax.plot(np.r_[theta, theta[0] + 2 * np.pi], hole + np.r_[medians, medians[0]] - lower,
                color='white', lw=1.3)
        ax.plot([0, 0], [hole, radii[-1]], color='#a4a4a4', lw=.9)
        animal = trials.loc[trials.session.eq(session), 'animal'].iloc[0]
        ax.set_title(f'{session[:10]} · animal {animal}\n{len(group):,} trials',
                     fontsize=12, color=color, pad=27)
        ax.text(0, 0, '64D', ha='center', va='center', fontsize=9, color='#4a4a4a')
        q = np.quantile(group, [.10, .25, .50, .75, .90], axis=0)
        for position, d in enumerate(order):
            rows.append(dict(session=session, animal=animal, trials=len(group),
                             dimension=int(d), phase='pre' if d < 32 else 'post',
                             state_dimension=int(d % 32 + 1), clockwise_position=position,
                             angle_degrees=np.degrees(theta[position]),
                             mean=group[:, d].mean(), q10=q[0, d], q25=q[1, d],
                             median=q[2, d], q75=q[3, d], q90=q[4, d],
                             next_dimension_distance=distances[d, order[(position + 1) % len(order)]]))
    cax = fig.add_axes([.905, .30, .018, .39])
    fig.colorbar(mesh, cax=cax, label=f'Trials per {cfg.radial_bin_width:g}-unit activation bin (%)\n'
                                    'Square-root color scale · shared across panels')
    fig.suptitle('Circular density profiles of population-state embeddings', fontsize=19, y=.975)
    fig.text(.48, .933, 'Angle = latent dimension  ·  Radius = signed activation value  ·  Color = frequency across trials',
             ha='center', fontsize=11)
    fig.legend(handles=[Line2D([], [], color='#444444', lw=1.5, label='White curve: median activation'),
                        Line2D([], [], color='#57d9dc', ls='--', label='Cyan dashed ring: zero activation')],
               loc='upper center', bbox_to_anchor=(.48, .914), ncol=2, frameon=False, fontsize=10)
    fig.text(.065, .045,
             'Same 64 dimensions and angular order: blue B01–32 = before cue (−1 to 0 s); brown A01–32 = after cue (0 to +1 s).\n'
             'Nearby sectors have similar activation distributions across sessions (quantile-profile distance; sessions equally weighted).\n'
             'Shared raw activation range; no per-session or per-dimension rescaling. Negative values lie inside the zero ring.\n'
             f'Histograms smoothed radially by {cfg.radial_smoothing_bins * cfg.radial_bin_width:g} activation units; no smoothing between dimensions.\n'
             'Angular order is a display choice, not a physical or biological angle; it emphasizes distribution similarity, not trial-by-trial coactivation.',
             fontsize=9.5, color='#454b52')
    fig.savefig(output / 'session_circular_density_profiles.png', dpi=220, facecolor='white')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / 'dimension_profiles.csv', index=False)
    print(f'Saved {output / "session_circular_density_profiles.png"}')
    print(f'Activation range: {lower:g} to {upper:g}; {len(edges)-1} bins; 64 sectors; normalized to 100% per sector.')
    print('Median distance of adjacent dimensions:', np.median(distances[order, np.roll(order, -1)]))
    print('Median distance of all dimension pairs:', np.median(distances[np.triu_indices(64, 1)]))
