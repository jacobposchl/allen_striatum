"""Fixed-coordinate neuron UMAP overlays with strictly preceding task histories."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.reconstruction.latent_map_plots import PALETTES


HORIZONS = (10, 5, 3)
UNKNOWN_COLOR = '#bdbdbd'
INFINITY_COLOR = '#d01c8b'


def preceding_task_history(trials):
    """Use the preceding N task rows; unknown/no-choice outcomes invalidate a window."""
    if not trials.stored_trial_index.is_unique or not trials.goCue_start_time.is_monotonic_increasing:
        raise ValueError('Expected unique chronological original task trials')
    np.testing.assert_array_equal(trials.stored_trial_index, np.arange(len(trials)))
    known = trials.rewarded.where(trials.usable & trials.animal_response.isin([0, 1])
                                   & trials.rewarded.isin([0, 1]))
    result = trials[['stored_trial_index']].copy()
    result['previous_trial_rewarded'] = known.shift(1)
    if (known.shift(1).notna() & trials.outcome_time.shift(1).ge(trials.goCue_start_time)).any():
        raise ValueError('Previous outcome occurs after the current cue')
    for horizon in HORIZONS:
        rewards = known.shift(1).rolling(horizon, min_periods=horizon).sum()
        omissions = horizon - rewards
        last_outcome = trials.outcome_time.shift(1).rolling(horizon, min_periods=horizon).max()
        if (rewards.notna() & last_outcome.ge(trials.goCue_start_time)).any():
            raise ValueError('History includes an outcome not yet observed at the current cue')
        prefix = f'previous_{horizon}'
        result[f'{prefix}_rewards'] = rewards
        result[f'{prefix}_omissions'] = omissions
        with np.errstate(divide='ignore', invalid='ignore'):
            result[f'{prefix}_reward_omission_ratio'] = rewards / omissions
    return result.set_index('stored_trial_index')


def plot_overlays(frame, unit, epoch, output, cfg):
    specs = [
        ('outcome', 'Outcome', 'category'),
        ('response_rate_hz', 'Observed response firing rate', 'rate'),
        ('baseline_rate_hz', 'Observed baseline firing rate', 'rate'),
        ('choice', 'Left versus right choice', 'category'),
        ('previous_10_reward_omission_ratio', 'Previous 10 trials · rewards / omissions', 'history'),
        ('previous_5_reward_omission_ratio', 'Previous 5 trials · rewards / omissions', 'history'),
        ('previous_3_reward_omission_ratio', 'Previous 3 trials · rewards / omissions', 'history'),
        ('chosen_reward_probability', 'Reward probability of chosen side', 'probability'),
        ('previous_outcome', 'Previous trial rewarded?', 'category'),
    ]
    palettes = dict(PALETTES, previous_outcome={
        'Rewarded': '#009e73', 'Omission': '#e69f00', 'Unknown / no choice': UNKNOWN_COLOR})
    points = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    x, y = points.umap1.to_numpy(), points.umap2.to_numpy()
    fig, axes = plt.subplots(3, 3, figsize=(17, 17))
    history_norm = Normalize(0, np.log1p(max(HORIZONS) - 1))
    rate_max = max(frame.response_rate_hz.max(), frame.baseline_rate_hz.max())
    rate_norm = Normalize(0, np.log1p(rate_max))
    for ax, (field, title, kind) in zip(axes.flat, specs):
        values = points[field].to_numpy()
        if kind == 'category':
            palette = palettes[field]
            if not points[field].isin(palette).all():
                raise ValueError(f'Unknown categories in {field}')
            ax.scatter(x, y, c=points[field].map(palette), s=23, alpha=.9, edgecolors='white', linewidths=.2)
            handles = [Line2D([], [], ls='', marker='o', color=color, markersize=6,
                       label=f'{label} (n={np.sum(values == label)})')
                       for label, color in palette.items() if np.any(values == label)]
            ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.01),
                      ncol=1 if field == 'previous_outcome' else 2, frameon=False, fontsize=9)
        else:
            finite = np.isfinite(values)
            if kind == 'history':
                colors, norm, color_label = np.log1p(values[finite]), history_norm, 'Rewards / omissions (log color scale)'
            elif kind == 'rate':
                colors, norm, color_label = np.log1p(values[finite]), rate_norm, 'Firing rate (Hz; log color scale)'
            else:
                colors, norm, color_label = values[finite], Normalize(0, 1), 'Programmed reward probability'
            artist = ax.scatter(x[finite], y[finite], c=colors, norm=norm, cmap='viridis',
                                s=23, alpha=.9, edgecolors='white', linewidths=.2)
            handles = []
            for mask, color, label in [(np.isnan(values), UNKNOWN_COLOR, 'Incomplete / unknown history'),
                                       (np.isposinf(values), INFINITY_COLOR, '∞ · all preceding trials rewarded')]:
                if mask.any():
                    ax.scatter(x[mask], y[mask], color=color, s=27, alpha=.95, edgecolors='white', linewidths=.3)
                    handles.append(Line2D([], [], ls='', marker='o', color=color, markersize=6,
                                          label=f'{label} (n={mask.sum()})'))
            if handles:
                ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.01),
                          frameon=False, fontsize=8)
            color_axis = ax.inset_axes([.15, -.15, .7, .045])
            bar = fig.colorbar(artist, cax=color_axis, orientation='horizontal')
            bar.set_label(color_label, fontsize=9)
            if kind == 'history':
                ticks = [0, .5, 1, 2, 4, 9]
                bar.set_ticks(np.log1p(ticks), labels=[str(t) for t in ticks])
            elif kind == 'rate':
                ticks = np.array([0, 1, 2, 5, 10, 20, 50, 100, 200])
                ticks = ticks[ticks <= rate_max]
                bar.set_ticks(np.log1p(ticks), labels=[str(t) for t in ticks])
            else:
                bar.set_ticks([0, .1, .4, .7, 1])
            bar.ax.tick_params(labelsize=8)
        for values, setter in [(x, ax.set_xlim), (y, ax.set_ylim)]:
            padding = .05 * np.ptp(values)
            setter(values.min() - padding, values.max() + padding)
        ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.set_title(title, fontsize=12, pad=65)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'Unit {cfg.unit_id} · {unit.ccf_acronym} · {unit.label}\n'
                 f'Identical saved UMAP in every panel · {len(frame)} trials · Checkpoint {epoch}', fontsize=18, y=.99)
    fig.text(.5, .015, 'Response: −0.5 to +3 s; baseline: −2 to −0.5 s relative to lick-bout onset. Both use raw observed spike rates.\n'
             'History uses strictly preceding task trials, not just plotted trials. Gray: incomplete or invalid history; magenta: infinite reward/omission ratio.\n'
             'Firing-rate panels share a color scale; history panels share a finite-ratio scale. Previous “correct” means rewarded, as requested.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.055, right=.98, top=.86, bottom=.09, hspace=.76, wspace=.27)
    path = output / f'unit_{cfg.unit_id}_trial_umap_overlays.png'
    fig.savefig(path, dpi=cfg.dpi)
    plt.close(fig)
    return path


def run(cfg):
    source, projections = Path(cfg.source), Path(cfg.output)
    output = projections / f'unit_{cfg.unit_id}_trial_overlays'
    if output.exists():
        raise FileExistsError(output)
    settings = OmegaConf.load(projections / f'unit_{cfg.unit_id}_settings.yaml')
    train_cfg = OmegaConf.load(source / 'config.yaml')
    inventory = pd.read_csv(source / 'recordings.csv')
    if len(inventory) != 1 or settings.source != str(source):
        raise ValueError('Expected matching single-session projection source')
    recording = inventory.iloc[0]
    directory = source / 'recordings' / str(recording.session)
    units, trials = pd.read_csv(directory / 'units.csv'), pd.read_csv(directory / 'trials.csv')
    points = pd.read_csv(projections / f'unit_{cfg.unit_id}_coordinates.csv')
    matches = np.flatnonzero(units.id.eq(cfg.unit_id))
    if len(matches) != 1 or not points.unit_id.eq(cfg.unit_id).all() or points.stored_trial_index.duplicated().any():
        raise ValueError('Invalid neuron or trial identities')
    neuron = int(matches[0])
    rows = pd.Index(trials.stored_trial_index).get_indexer(points.stored_trial_index)
    if (rows < 0).any():
        raise ValueError('Projection trial missing from recording cache')
    selected = trials.iloc[rows].reset_index(drop=True)
    np.testing.assert_array_equal(points.condition, selected.condition)
    data_cfg = train_cfg.data
    with np.load(source / 'cache' / f'{recording.session}.npz') as cache:
        counts = cache['counts'][rows, neuron].astype(float)
    points['response_rate_hz'] = counts.sum(axis=1) / (data_cfg.response_stop_s - data_cfg.response_start_s)
    with Recording(Path(recording.source_path)) as raw:
        if raw.identity != recording.source_identity:
            raise ValueError('Recording identity differs from model data')
        audited, _ = audit_trials(raw, allow_no_opto=True)
        original = audited.set_index('stored_trial_index').loc[points.stored_trial_index]
        for field in ['animal_response', 'rewarded', 'reward_probabilityL', 'reward_probabilityR']:
            np.testing.assert_array_equal(original[field], selected[field])
        history = preceding_task_history(audited)
        spikes = raw.spikes(int(units.iloc[neuron].source_unit_row)) - float(raw.info['origin_s'])
        edges = selected.onset_s.to_numpy()[:, None] + [data_cfg.baseline_start_s, data_cfg.baseline_stop_s]
        baseline_counts = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1).ravel()
    points['baseline_spike_count'] = baseline_counts
    points['baseline_rate_hz'] = baseline_counts / (data_cfg.baseline_stop_s - data_cfg.baseline_start_s)
    points['outcome'] = np.where(selected.rewarded.eq(1), 'Reward', 'Omission')
    points['choice'] = np.where(selected.animal_response.eq(0), 'Left', 'Right')
    points['chosen_reward_probability'] = np.where(selected.animal_response.eq(0),
        selected.reward_probabilityL, selected.reward_probabilityR)
    for field in history.columns:
        points[field] = points.stored_trial_index.map(history[field])
    points['previous_outcome'] = points.previous_trial_rewarded.map({1.: 'Rewarded', 0.: 'Omission'}).fillna('Unknown / no choice')
    if not points.chosen_reward_probability.between(0, 1).all():
        raise ValueError('Invalid chosen reward probabilities')
    output.mkdir()
    points.to_csv(output / 'trial_overlay_values.csv', index=False)
    config = OmegaConf.create(dict(source=str(source), unit_id=int(cfg.unit_id), checkpoint_epoch=int(settings.checkpoint_epoch),
        coordinates=str(projections / f'unit_{cfg.unit_id}_coordinates.csv'),
        history='Literal R/O over the preceding 10, 5, or 3 original task trials; excludes current trial. Full history required. No-choice or unusable task trials invalidate windows; analysis-excluded but valid task trials count normally. Zero omissions produces positive infinity.',
        response_rate='Raw observed counts / 3.5 s, -0.5 to +3 s relative to bout onset.',
        baseline_rate='Raw observed baseline counts / 1.5 s, -2 to -0.5 s relative to bout onset; no prior shrinkage.',
        chosen_probability='Programmed probability for the side chosen on the current trial, not bait availability.',
        previous_correct='Rewarded status of immediately preceding original task trial; no-choice or unusable preceding trial is unknown.',
        missing={f'previous_{n}':int(points[f'previous_{n}_reward_omission_ratio'].isna().sum()) for n in HORIZONS},
        infinite={f'previous_{n}':int(np.isposinf(points[f'previous_{n}_reward_omission_ratio']).sum()) for n in HORIZONS}))
    OmegaConf.save(config, output / 'config.yaml')
    path = plot_overlays(points, units.iloc[neuron], settings.checkpoint_epoch, output, cfg)
    print(f'Preserved {len(points)} UMAP points; epoch {settings.checkpoint_epoch}.', flush=True)
    print(f'Missing histories: {dict(config.missing)}; infinite ratios: {dict(config.infinite)}', flush=True)
    print(path.resolve(), flush=True)
