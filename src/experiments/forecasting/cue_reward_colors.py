"""Reward history and task-probability colors on an existing cue-trial UMAP."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.data.task import audit_trials


def reward_colors(coordinates, trials):
    """Use the preceding ten actual trial rows; never skip invalid trials or use current reward."""
    trials = trials.sort_values('stored_trial_index').copy()
    if trials.stored_trial_index.duplicated().any() or not np.array_equal(
            trials.stored_trial_index, np.arange(len(trials))):
        raise ValueError('History requires the complete original trial sequence')
    if not trials.goCue_start_time.is_monotonic_increasing:
        raise ValueError('Trial chronology is not ordered by cue time')
    valid = trials.usable & trials.animal_response.isin([0, 1]) & trials.rewarded.isin([0, 1])
    trials['past10_reward_count'] = trials.rewarded.where(valid).shift(1).rolling(10, min_periods=10).sum()
    trials['past10_reward_fraction'] = trials.past10_reward_count / 10
    source = trials.set_index('stored_trial_index').loc[coordinates.stored_trial_index]
    if not valid.to_numpy()[coordinates.stored_trial_index.to_numpy(int)].all():
        raise ValueError('A plotted trial is not a valid choice/outcome trial')
    for name in ['goCue_start_time', 'animal_response', 'rewarded', 'reward_probabilityL', 'reward_probabilityR']:
        if not np.allclose(coordinates[name], source[name], equal_nan=True):
            raise ValueError(f'Saved coordinates and current recording disagree: {name}')
    result = coordinates.copy()
    for name in ['past10_reward_count', 'past10_reward_fraction']:
        result[name] = source[name].to_numpy()
    result['history_prediction_error'] = result.rewarded - result.past10_reward_fraction
    result['absolute_history_prediction_error'] = result.history_prediction_error.abs()
    result['chosen_spout_probability'] = np.where(result.animal_response.eq(0),
                                                 result.reward_probabilityL, result.reward_probabilityR)
    return result


def plot_colors(table, output, session):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    from matplotlib.lines import Line2D

    panels = {
        'reward_history': [
            ('past10_reward_count', 'Rewards in preceding 10 trials', 'Rewards (0 = all omissions; 10 = all rewards)', 'viridis', 0, 10),
            ('history_prediction_error', 'Signed history prediction-error proxy', 'Current reward − preceding-10 reward fraction', 'RdBu_r', -1, 1),
            ('absolute_history_prediction_error', 'Magnitude of history prediction-error proxy', '|Current reward − preceding-10 reward fraction|', 'magma', 0, 1),
        ],
        'reward_probabilities': [
            ('reward_probabilityL', 'Left spout probability', 'Programmed reward probability', 'viridis', 0, 1),
            ('reward_probabilityR', 'Right spout probability', 'Programmed reward probability', 'viridis', 0, 1),
            ('chosen_spout_probability', 'Chosen spout probability', 'Programmed reward probability', 'viridis', 0, 1),
        ],
    }
    points = table.iloc[np.random.default_rng(0).permutation(len(table))]
    for name, specs in panels.items():
        fig, axes = plt.subplots(1, 3, figsize=(17, 6.6))
        fig.subplots_adjust(left=.035, right=.99, top=.82, bottom=.31, wspace=.2)
        for axis, (column, title, label, cmap, low, high) in zip(axes, specs):
            known = points[column].notna()
            axis.scatter(points.umap_1[~known], points.umap_2[~known], color='#d1d4d8', s=23,
                         edgecolors='white', linewidths=.2)
            scale = dict(vmin=low, vmax=high)
            if column == 'past10_reward_count':
                cmap = plt.get_cmap(cmap, 11)
                scale = dict(norm=BoundaryNorm(np.arange(-.5, 11.5), cmap.N))
            scatter = axis.scatter(points.umap_1[known], points.umap_2[known], c=points[column][known],
                                   cmap=cmap, s=23, alpha=.95, edgecolors='white', linewidths=.2, **scale)
            axis.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal', xticks=[], yticks=[])
            for spine in axis.spines.values():
                spine.set_visible(False)
            bar = fig.colorbar(scatter, ax=axis, orientation='horizontal', fraction=.055, pad=.10)
            bar.set_label(label, fontsize=9)
            bar.set_ticks(np.arange(11) if column == 'past10_reward_count' else
                          [-1, -.5, 0, .5, 1] if low == -1 else [0, .1, .4, .7, 1] if name == 'reward_probabilities' else [0, .5, 1])
        date = pd.Timestamp(session[:10]).strftime('%B %d')
        fig.suptitle(f'{date} · cue-centered trial states · same UMAP coordinates', fontsize=18, y=.96)
        if name == 'reward_history':
            missing = int(table.past10_reward_count.isna().sum())
            fig.legend(handles=[Line2D([], [], marker='o', linestyle='', color='#d1d4d8',
                                      label=f'Incomplete or invalid preceding-10 history ({missing} trials)')],
                       loc='lower center', bbox_to_anchor=(.5, .13), frameon=False, fontsize=10)
            note = ('Current trial excluded from history; ten consecutive original trials required, all with valid choice/outcome.\n'
                    'Positive error: reward above recent average. Negative error: omission below recent average.\n'
                    'A history-based descriptive proxy, not a fitted estimate of the animal’s expected reward.')
        else:
            note = ('Recorded schedule values: 0.1, 0.4, 0.7. Left/right show the task settings on the current trial.\n'
                    'The task uses baiting: these programmed probabilities need not equal reward availability on that trial.')
        fig.text(.5, .035, f'{len(table)} trials · concatenated 32D pre-cue + 32D post-cue states (−1 to +1 s)\n' + note,
                 ha='center', fontsize=10, linespacing=1.5, color='#454b52')
        fig.savefig(output / f'cue_trial_umap_{name}.png', dpi=200, facecolor='white')
        plt.close(fig)


def run(source):
    source = Path(source)
    cfg = OmegaConf.load(source / 'config.yaml')
    coordinates = pd.read_csv(source / 'coordinates.csv')
    with Recording(cfg.recording) as recording:
        if recording.identity != cfg.source_identity:
            raise ValueError('Recording identity differs from the saved trial analysis')
        trials, info = audit_trials(recording)
    table = reward_colors(coordinates, trials)
    output = source / 'reward_colors'
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output / 'coordinates.csv', index=False)
    plot_colors(table, output, info['session'])
    print(f'Saved {len(table)} unchanged trial coordinates; {table.past10_reward_count.notna().sum()} complete histories: {output}')
    print(f'Observed past-10 reward count range: {table.past10_reward_count.min():g}–{table.past10_reward_count.max():g}')
