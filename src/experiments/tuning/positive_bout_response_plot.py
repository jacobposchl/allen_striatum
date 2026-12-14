"""Encode coarse response timing by hue and positive baseline departure by intensity."""
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np


def plot_positive_response(cfg, latency, amplitude, counts, output):
    edges = np.arange(float(cfg.response_start_s), float(cfg.response_stop_s) + 1e-8,
                      float(cfg.bin_size_s))
    colors = np.array([to_rgb(c) for c in
                       ['#3b4cc0', '#7b3294', '#007f9f', '#00875a',
                        '#a38c00', '#df7f00', '#c53030']])
    if len(edges) - 1 != len(colors):
        raise ValueError('This figure requires seven response intervals')
    maximum = float(np.nanmax(amplitude))
    scale_max = maximum if maximum > 0 else 1.0
    plt.rcParams.update({'font.size': 14, 'axes.titlesize': 19})
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), sharey=True)
    half = int(cfg.rolling_trials) // 2
    conditions = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
    for c, (condition, ax) in enumerate(zip(conditions, axes.ravel())):
        first, stop = half, counts[c] - half
        times = latency[c, :, first:stop]
        values = amplitude[c, :, first:stop]
        valid = np.isfinite(times) & np.isfinite(values)
        indices = np.searchsorted(edges, np.where(valid, times, edges[0]), side='right') - 1
        indices = np.clip(indices, 0, len(colors) - 1)
        intensity = np.where(valid, np.log1p(values) / np.log1p(scale_max), 0)
        rgb = 1 - intensity[..., None] * (1 - colors[indices])
        ax.imshow(rgb, aspect='auto', interpolation='nearest',
                  extent=[first+.5, stop+.5, latency.shape[1]+.5, .5])
        ax.set(title=condition.replace('_', ' · ').upper(), yticks=[],
               xticks=np.r_[first+1, np.arange(25, stop+1, 25)])
    fig.subplots_adjust(left=.06, right=.74, bottom=.12, top=.82,
                        hspace=.23, wspace=.13)
    fig.suptitle('Lick-relative response timing within trial types', fontsize=26, y=.975)
    fig.text(.40, .918,
             f'{cfg.rolling_trials}-trial average · Same neuron ordering in each panel · Baseline −2 to −0.5 s',
             ha='center', fontsize=14)
    fig.text(.40, .878, '500-ms bins · Largest positive ΔFR · White = no elevation above baseline',
             ha='center', fontsize=14)
    fig.supylabel('Neurons', x=.015, y=.47, fontsize=22)
    fig.supxlabel('Trials – chronological', x=.40, y=.035, fontsize=21)

    # A two-dimensional key makes both encodings explicit, using the same scale as the data.
    key = fig.add_axes([.835, .31, .14, .38])
    strength = np.linspace(0, 1, 256)
    key_rgb = 1 - strength[None, :, None] * (1 - colors[:, None, :])
    key.imshow(key_rgb, aspect='auto', interpolation='nearest', extent=[0, 1, 7, 0])
    labels = [f'{a:g} to {b:g}' for a, b in zip(edges[:-1], edges[1:])]
    key.set_yticks(np.arange(7)+.5, labels=labels)
    candidates = np.array([0, 1, 5, 20, 100, 500], dtype=float)
    ticks = candidates[np.log1p(candidates)/np.log1p(scale_max) < .85]
    ticks = np.r_[ticks, scale_max]
    key.set_xticks(np.log1p(ticks)/np.log1p(scale_max), labels=[f'{v:.3g}' for v in ticks])
    key.tick_params(labelsize=11)
    key.set_title('Time interval (s)', fontsize=15, pad=15)
    key.set_xlabel('Positive ΔFR (Hz)\nShared log(1 + ΔFR) scale', fontsize=13, labelpad=12)
    for boundary in range(1, 7):
        key.axhline(boundary, color='white', lw=1)
    path = output / 'condition_bout_positive_response_500ms.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f'Shared magnitude range: 0–{maximum:.3g} Hz; exact ties select the earlier interval', flush=True)
    print(path, flush=True)
