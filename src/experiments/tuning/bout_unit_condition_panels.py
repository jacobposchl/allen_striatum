"""Condition-separated panels for multiple units using cached within-trial responses."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.experiments.tuning.single_unit_bout_evolution import CONDITIONS, draw_heatmaps


def plot_condition_unit_columns(cfg):
    source = resolve(cfg.output)
    output = source / 'by_condition'
    if cfg.get('normalization') != 'trial_window':
        raise ValueError('This layout expects cached within-trial z-scores')
    with np.load(source / 'cache/trial_firing_rates.npz') as data:
        zscores, unit_ids = data['trial_values'], data['unit_ids']
        trial_ids, edges = data['trial_indices'], data['edges_s']
    trials = pd.read_csv(source / 'displayed_trials.csv')
    np.testing.assert_array_equal(trial_ids, trials.trial_index)
    np.testing.assert_array_equal(unit_ids, cfg.unit_ids)
    if not trials.onset_s.is_monotonic_increasing:
        raise ValueError('Expected chronological trial rows')
    units = pd.read_csv(resolve(cfg.source) / 'units.csv').set_index('id').loc[unit_ids].reset_index()
    window, minimum = int(cfg.rolling_trials), int(cfg.minimum_trials)
    if window < 1 or window % 2 != 1 or not 1 <= minimum <= window:
        raise ValueError('Invalid centered trial window')
    counts = np.array([trials.condition.eq(condition).sum() for condition in CONDITIONS])
    if (counts == 0).any():
        raise ValueError('Expected trials in every condition')
    heatmaps = np.full((len(units), 4, counts.max(), zscores.shape[-1]), np.nan)
    support = np.zeros((len(units), 4, counts.max()), dtype=int)
    for c, condition in enumerate(CONDITIONS):
        selected = np.flatnonzero(trials.condition.eq(condition))
        for u in range(len(units)):
            values = zscores[u, selected]
            means = pd.DataFrame(values).rolling(window, center=True, min_periods=minimum).mean().to_numpy()
            valid = pd.Series(np.isfinite(values).all(axis=1).astype(int)).rolling(
                window, center=True, min_periods=1).sum().to_numpy()
            heatmaps[u, c, :len(selected)] = means
            support[u, c, :len(selected)] = valid
            # Verify each average contains only neighboring trials of this condition.
            for rank in range(len(selected)):
                local = values[max(0, rank-window//2):min(len(selected), rank+window//2+1)]
                local = local[np.isfinite(local).all(axis=1)]
                expected = local.mean(axis=0) if len(local) >= minimum else np.full(values.shape[-1], np.nan)
                np.testing.assert_allclose(means[rank], expected, atol=1e-12, equal_nan=True)
    current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    current.colored_condition_titles = False
    current.color_scale = 'linear'
    current.output = str(output)
    cap = float(cfg.neural_color_limit)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig = plt.figure(figsize=(8*len(units), 10))
    grid = fig.add_gridspec(1, len(units), left=.07, right=.90, top=.82, bottom=.12, wspace=.24)
    for u, unit in enumerate(units.itertuples()):
        inner = grid[u].subgridspec(2, 2, wspace=.22, hspace=.28)
        axes = np.array([[fig.add_subplot(inner[row, col]) for col in range(2)] for row in range(2)])
        image, _ = draw_heatmaps(current, heatmaps[u], counts, axes, norm=Normalize(-cap, cap))
        label = 'Unknown' if unit.label == 'Unlabeled' else unit.label
        bounds = grid[u].get_position(fig)
        fig.text((bounds.x0+bounds.x1)/2, .875,
                 f'Unit {unit.id} · {unit.ccf_acronym} · {label} · {unit.decoder_label.upper()}',
                 ha='center', fontsize=16)
    fig.suptitle('December 10', fontsize=23, y=.98)
    fig.text(.485, .935, f'{1000*cfg.bin_size_s:g} ms bins · within-trial z-scores · {window}-trial mean within each condition',
             ha='center', fontsize=12)
    fig.supxlabel('Time from lick-bout onset (s)', x=.485, y=.045, fontsize=14)
    fig.supylabel('Trial within condition (first → last)', x=.015, y=.47, fontsize=14)
    cax = fig.add_axes([.93, .25, .013, .43])
    fig.colorbar(image, cax=cax, extend='both', label='Mean within-trial firing-rate z-score')
    output.mkdir(exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    filename = f'units_{"_".join(map(str,unit_ids))}_bout_onset_by_condition_{1000*cfg.bin_size_s:g}ms_zscore_average{window}.png'
    fig.savefig(output / filename, dpi=220, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    np.savez_compressed(output / 'cache/condition_responses.npz', heatmaps_z=heatmaps,
        valid_trials=support, trial_counts=counts, unit_ids=unit_ids, conditions=np.array(CONDITIONS), edges_s=edges)
    trials['condition_trial'] = trials.groupby('condition').cumcount()+1
    trials.to_csv(output / 'displayed_trials.csv', index=False)
    OmegaConf.save(current, output / 'config.yaml')
    (output / 'methods.txt').write_text(
        f'Source per-trial z-scores: {source}/cache/trial_firing_rates.npz\n'
        'Each neuron/trial was normalized across the entire displayed response window before averaging. '
        f'For each condition separately, take a centered {window}-trial mean with {window//2} preceding and '
        f'{window//2} following same-condition trials. Truncate at condition edges; require {minimum} defined '
        'trials. No averaging across choice/outcome conditions or additional temporal smoothing. '
        'Trial ranks run chronologically from top to bottom within each condition. '
        f'Shared linear colors from -{cap:g} to +{cap:g}; larger magnitudes saturate. '
        'Gray indicates insufficient defined trials.\n')
    print(dict(zip(CONDITIONS, counts.tolist())), flush=True)
    print(output / filename, flush=True)
