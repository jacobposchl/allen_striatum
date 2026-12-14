"""Matched validation comparison of reconstruction models with and without repulsion."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.experiments.reconstruction.glm_benchmark import prepare
from src.experiments.reconstruction.glm_modulation_gallery import (
    CONDITIONS, MIN_TRIALS_PER_NEURON, centered_moments, correlation)


def run(cfg, repulsion_source, output):
    torch.set_num_threads(cfg.cpu_threads)
    reference = prepare(cfg)
    repulsion_cfg = OmegaConf.create(OmegaConf.to_container(cfg))
    repulsion_cfg.source = str(repulsion_source)
    repulsion = prepare(repulsion_cfg)
    pd.testing.assert_frame_equal(reference['trials'], repulsion['trials'])
    pd.testing.assert_frame_equal(reference['units'], repulsion['units'])
    for name in ('held', 'hidden', 'bin_counts', 'baseline', 'scale'):
        np.testing.assert_array_equal(reference[name], repulsion[name], err_msg=f'Mismatch: {name}')
    held = reference['held']
    observed = reference['bin_counts'][held].astype(float)
    mask = reference['hidden'][held] & (observed.sum(-1) > 5)[..., None]
    predictions = {
        name: (data['reconstruction'][held].astype(float) * data['scale'][None, :, None]
               + data['baseline'][held, :, None]) * .1
        for name, data in [('non_repulsion', reference), ('repulsion', repulsion)]}
    trials = reference['trials'].iloc[held]
    rows = []
    for n, unit in enumerate(reference['units'].itertuples()):
        totals = {name: np.zeros(3) for name in predictions}
        trial_count = bin_count = 0
        for condition in CONDITIONS:
            selected = trials.condition.eq(condition).to_numpy()
            for name, prediction in predictions.items():
                moments, valid = centered_moments(observed[selected, n], prediction[selected, n], mask[selected, n])
                totals[name] += moments
            trial_count += int(valid.any(-1).sum())
            bin_count += int(valid.sum())
        scores = {name + '_r': correlation(value) for name, value in totals.items()}
        rows.append(dict(unit_id=unit.id, region=unit.ccf_acronym, cell_type=unit.label,
                         contributing_trials=trial_count, scored_bins=bin_count, **scores))
    scores = pd.DataFrame(rows)
    scores['delta_r'] = scores.repulsion_r - scores.non_repulsion_r
    scores['eligible'] = ((scores.contributing_trials >= MIN_TRIALS_PER_NEURON)
                          & np.isfinite(scores[['non_repulsion_r', 'repulsion_r']]).all(axis=1))
    # Reproduce the original gallery score independently before comparing models.
    old_path = Path(cfg.output) / 'neuron_trial_comparison/trial_modulation_gallery/neuron_modulation_scores.csv'
    old = pd.read_csv(old_path).set_index('unit_id').reindex(scores.unit_id)
    np.testing.assert_allclose(scores.non_repulsion_r, old.reconstruction_r, atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(scores.contributing_trials, old.contributing_trials)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / 'neuron_modulation_scores.csv', index=False)
    eligible = scores[scores.eligible]
    if eligible.empty:
        raise ValueError('No eligible neurons with defined correlations for both models.')
    values = eligible[['non_repulsion_r', 'repulsion_r']].to_numpy()
    lower = max(-1, np.floor((min(0, values.min()) - .04) * 10) / 10)
    upper = min(1, np.ceil((values.max() + .04) * 10) / 10)
    wins = int((eligible.delta_r > 0).sum())
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.subplots_adjust(left=.14, right=.95, bottom=.10, top=.85)
    ax.plot([lower, upper], [lower, upper], '--', color='.45', linewidth=1.3, zorder=1)
    ax.scatter(eligible.non_repulsion_r, eligible.repulsion_r, s=35, c='#237e9a',
               alpha=.8, edgecolors='white', linewidths=.45, zorder=3)
    ax.set(xlim=(lower, upper), ylim=(lower, upper), xlabel='Non-repulsion model R',
           ylabel='Repulsion model R')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.text(.04, .96, f'Repulsion higher: {wins}/{len(eligible)} ({wins / len(eligible):.1%})',
            transform=ax.transAxes, va='top', fontsize=11)
    fig.suptitle('December 10 · Trial-to-trial modulation', fontsize=18, y=.96)
    fig.text(.5, .91, f'Each point = one neuron · {len(eligible)} neurons', ha='center', fontsize=11)
    path = output / 'repulsion_vs_non_repulsion_modulation.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(f'Matched data and masks. {len(eligible)} eligible neurons; repulsion higher for {wins} ({wins/len(eligible):.1%}).')
    print(f'Median paired change: {eligible.delta_r.median():+.6f}; mean: {eligible.delta_r.mean():+.6f}')
    print(f'Median R: non-repulsion {eligible.non_repulsion_r.median():.6f}; repulsion {eligible.repulsion_r.median():.6f}')
    print(path.resolve())
