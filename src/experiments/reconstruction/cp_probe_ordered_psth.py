"""Observed, unsmoothed PSTHs in one neuron order set by a saved probe."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint


CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    session = checkpoint['recording']
    units = pd.read_csv(source / 'recordings' / session / 'units.csv')
    trials = pd.read_csv(source / 'recordings' / session / 'trials.csv')
    if checkpoint['unit_ids'] != units.id.astype(int).tolist():
        raise ValueError('Checkpoint and unit metadata orders differ.')
    if checkpoint['trial_split'] != trials.split.tolist():
        raise ValueError('Checkpoint and trial metadata differ.')
    scores = pd.read_csv(cfg.scores)
    if scores.unit_id.duplicated().any() or not np.isfinite(scores.full_fit_margin).all():
        raise ValueError('Expected unique neurons with finite probe margins.')
    if set(scores.unit_id) != set(units.loc[units.ccf_acronym.eq('CP'), 'id']):
        raise ValueError('Probe scores must cover every CP neuron exactly.')
    ordered = scores.sort_values(['full_fit_margin', 'unit_id']).reset_index(drop=True)
    indices = units.set_index('id').index.get_indexer(ordered.unit_id)
    np.testing.assert_array_equal(units.iloc[indices].label.to_numpy(), ordered.recorded_cell_type.to_numpy())
    settings = checkpoint['config']['data']
    dt = float(cfg.bin_size_s)
    if not np.isclose(dt, settings['bin_size_s']):
        raise ValueError('Requested bins differ from cached spike-count bins.')
    with np.load(source / 'cache' / f'{session}.npz') as cache:
        counts = cache['counts'][:, indices].astype(float)
    if counts.shape[:2] != (len(trials), len(ordered)):
        raise ValueError('Cached count shape differs from metadata.')
    edges = settings['response_start_s'] + np.arange(counts.shape[-1] + 1) * dt
    if not np.allclose(edges[[0, -1]], [-.5, 3.]):
        raise ValueError('Expected a −0.5 to +3 second response window.')
    masks = [trials.condition.eq(condition).to_numpy() for condition in CONDITIONS]
    if not all(mask.any() for mask in masks):
        raise ValueError('Each trial category must have observed trials.')
    rates = np.stack([counts[mask].mean(0) / dt for mask in masks])
    centered = rates - rates.mean(-1, keepdims=True)
    scale = rates.std(-1, keepdims=True)
    zscores = np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 1e-9)
    defined = scale[..., 0] > 1e-9
    np.testing.assert_allclose(zscores[defined].mean(-1), 0, atol=1e-12)
    np.testing.assert_allclose(zscores[defined].std(-1), 1, atol=1e-12)
    if np.any(np.diff(ordered.full_fit_margin) < 0):
        raise ValueError('Probe ordering is not monotonic.')
    ordered.insert(0, 'row_rank', np.arange(1, len(ordered) + 1))
    ordered.to_csv(output / 'neuron_row_order.csv', index=False)
    pd.DataFrame({'condition': CONDITIONS, 'trials': [int(mask.sum()) for mask in masks],
        'constant_response_rows': (~defined).sum(1)}).to_csv(output / 'trial_counts.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    cell_colors = {'D1': '#2860ed', 'D2': '#dc8000', 'Unlabeled': '#d3d8e1'}
    cell_codes = ordered.recorded_cell_type.map({label: i for i, label in enumerate(cell_colors)})
    if cell_codes.isna().any():
        raise ValueError('Unexpected recorded cell-type label in annotation strip.')
    region_color = '#9164c5'
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    for ax, condition, values in zip(axes.flat, CONDITIONS, zscores):
        for position, codes, palette in [
            (-.057, np.zeros(len(ordered)), [region_color]),
            (-.031, cell_codes.to_numpy(), list(cell_colors.values())),
        ]:
            strip = ax.inset_axes([position, 0, .016, 1])
            strip.imshow(codes[:, None], aspect='auto', interpolation='nearest',
                cmap=ListedColormap(palette), vmin=-.5, vmax=len(palette) - .5,
                extent=[0, 1, len(ordered) + .5, .5])
            strip.set_axis_off()
        artist = ax.imshow(values, aspect='auto', interpolation='nearest', cmap='RdBu_r',
            vmin=-float(cfg.zscore_limit), vmax=float(cfg.zscore_limit),
            extent=[edges[0], edges[-1], len(ordered) + .5, .5])
        ax.axvline(0, color='black', ls='--', lw=.8)
        ax.set(title=condition.replace('_', ' · ').upper(), yticks=[],
            xticks=np.arange(-.5, 3.01, .5), xlim=(-.5, 3))
        ax.title.set_fontsize(16)
        ax.tick_params(axis='x', labelsize=12)
    fig.suptitle('Trial-averaged firing around licking-bout onset', fontsize=23, y=.97)
    fig.legend(handles=[Patch(facecolor=region_color, label='CP')] +
        [Patch(facecolor=color, label=label) for label, color in cell_colors.items()],
        loc='upper center', bbox_to_anchor=(.5, .925), ncol=4, frameon=False, fontsize=12)
    fig.supxlabel('Time from licking-bout onset (s)', fontsize=15, y=.025)
    fig.supylabel('CP neurons · ordered by linear-probe score', fontsize=16, x=.025)
    fig.subplots_adjust(left=.10, right=.87, bottom=.095, top=.84, hspace=.32, wspace=.22)
    color_axis = fig.add_axes([.91, .25, .018, .48])
    colorbar = fig.colorbar(artist, cax=color_axis, extend='both', ticks=[-2, -1, 0, 1, 2])
    colorbar.set_label('Trial-averaged FR · row z-score', fontsize=14)
    fig.savefig(output / 'cp_probe_ordered_psth.png', dpi=int(cfg.dpi))
    plt.close(fig)
    print(f'{len(ordered)} CP neurons, {len(trials)} trials; {dt * 1000:g}-ms bins; no smoothing.')
    print(f'Ascending probe margin: {ordered.full_fit_margin.min():.3f} to {ordered.full_fit_margin.max():.3f}')
    print(f'Constant rows per condition: {(~defined).sum(1).tolist()}')
    print(output.resolve())
