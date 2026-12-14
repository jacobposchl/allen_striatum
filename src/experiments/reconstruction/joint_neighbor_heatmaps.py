"""Keep saved nearest-neighbor selections fixed while visualizing response shape."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def smooth_shape(values, bin_seconds, smoothing_seconds):
    smoothed = gaussian_filter1d(values.astype(float), smoothing_seconds / bin_seconds,
                                axis=-1, mode='reflect')
    scale = smoothed.std(axis=-1, keepdims=True)
    return np.divide(smoothed - smoothed.mean(axis=-1, keepdims=True), scale,
                     out=np.full_like(smoothed, np.nan), where=scale > 1e-12)


def plot_group(examples, metadata, responses, output, title, smoothing_ms, dpi):
    fig, axes = plt.subplots(len(examples), 2, figsize=(15, 4.5 * len(examples)),
                             squeeze=False, layout='constrained')
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#bdbdbd')
    conditions = {'left_reward': 'LR', 'right_reward': 'RR',
                  'left_omission': 'LO', 'right_omission': 'RO'}
    for row_index, example in enumerate(examples):
        frame = metadata[metadata.example.eq(example)].sort_values('rank')
        same = int(frame.iloc[1:].same_neuron.sum())
        same_trial = int(frame.iloc[1:].same_trial.sum())
        labels = [f"{'A' if r.rank == 0 else r.rank}   U{r.unit_id} · T{r.trial_index + 1}"
                  f" · {conditions[r.condition]} · {r.spikes} sp" for r in frame.itertuples()]
        for column, kind in enumerate(['Observed', 'Reconstructed']):
            ax = axes[row_index, column]
            im = ax.imshow(responses[example][column], aspect='auto', interpolation='nearest',
                           origin='upper', extent=(-.5, 3, 10.5, -.5), cmap=cmap, vmin=-3, vmax=3)
            ax.axvline(0, color='#299341', lw=1.2)
            ax.axhline(.5, color='black', lw=1.2)
            ax.set_xticks([-.5, 0, .5, 1, 1.5, 2, 2.5, 3])
            ax.set_yticks(np.arange(11))
            ax.set_yticklabels(labels if column == 0 else [], fontsize=9)
            ax.tick_params(axis='y', length=0)
            ax.set_title(f'{kind} · {same}/10 same neuron · {same_trial}/10 same trial', fontsize=12)
            ax.set_xlabel('Time from lick-bout onset (s)', fontsize=11)
    bar = fig.colorbar(im, ax=axes, shrink=.75, pad=.02, ticks=[-3, -2, -1, 0, 1, 2, 3])
    bar.set_label('Within-row z-score', fontsize=11)
    fig.suptitle(f'{title}\n100-ms Gaussian smoothing (σ) · Anchor A, then nearest neighbors 1–10'
                 .replace('100-ms', f'{smoothing_ms:g}-ms'), fontsize=15)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)
    print(output.resolve(), flush=True)


def run(cfg, smoothing_ms):
    if smoothing_ms <= 0:
        raise ValueError('Smoothing must be positive.')
    source = Path(cfg.source)
    examples_path = Path(cfg.output)
    output = examples_path / 'heatmaps'
    output.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(examples_path / 'example_neighbors.csv')
    curves = pd.read_csv(examples_path / 'example_curves.csv')
    units = pd.read_csv(source / 'recordings/2024-12-10/units.csv')
    trials = pd.read_csv(source / 'recordings/2024-12-10/trials.csv')
    with np.load(source / 'cache/2024-12-10.npz') as cache:
        trial_rows, neuron_rows = np.divmod(metadata.point_index.to_numpy(), len(units))
        observed = cache['counts'][trial_rows, neuron_rows]
    np.testing.assert_array_equal(units.id.to_numpy()[neuron_rows], metadata.unit_id)
    np.testing.assert_array_equal(trials.stored_trial_index.to_numpy()[trial_rows], metadata.trial_index)
    np.testing.assert_allclose(observed.sum(axis=1), metadata.spikes)
    if observed.shape[1] != 175:
        raise ValueError('Expected 20-ms counts over −0.5 to +3 seconds.')
    responses = {}
    for example, frame in metadata.groupby('example', sort=True):
        frame = frame.sort_values('rank')
        np.testing.assert_array_equal(frame['rank'], np.arange(11))
        decoded = curves[curves.example.eq(example)].pivot(index='rank', columns='time_s',
                                                           values='decoded_normalized')
        if decoded.shape != (11, 35) or not np.isfinite(decoded.to_numpy()).all():
            raise ValueError(f'Incomplete reconstructed curves for example {example}.')
        responses[example] = (
            smooth_shape(observed[frame.index] / .02, .02, smoothing_ms / 1000),
            smooth_shape(decoded.to_numpy(), .1, smoothing_ms / 1000))
    for rate in ['low', 'medium', 'high']:
        examples = metadata[metadata.rate_group.eq(rate)
                            & metadata.neighborhood.isin(['same', 'different'])].example.unique()
        plot_group(examples, metadata, responses, output / f'{rate}_firing_neighbors.png',
                   f'December 10 · {rate.capitalize()}-firing anchors', smoothing_ms, int(cfg.dpi))
    restricted = metadata[metadata.neighborhood.eq('different_neuron_and_trial')].example.unique()
    if len(restricted):
        plot_group(restricted, metadata, responses, output / 'different_neuron_and_trial.png',
                   'December 10 · Neighbors from different neurons and different trials',
                   smoothing_ms, int(cfg.dpi))
