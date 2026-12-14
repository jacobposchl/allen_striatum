"""Recolor existing neuron–trial UMAP coordinates using audited task observations."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.data.task import audit_trials


CHOICE_COLORS = {'Left': '#0072b2', 'Right': '#d55e00'}
OUTCOME_COLORS = {'Reward': '#009e73', 'Omission': '#e69f00'}
CONDITION_COLORS = {'Left · Reward': '#0072b2', 'Right · Reward': '#d55e00',
                    'Left · Omission': '#56b4e9', 'Right · Omission': '#cc79a7'}
SWITCH_COLORS = {'Stay': '#009e73', 'Switch': '#8e44ad'}
PROBABILITY_COLORS = {0.1: '#482475', 0.4: '#287d8e', 0.7: '#3cbd73'}


def task_features(audited, horizon):
    """Use the canonical choice sequence; invalid records occupy their original slots."""
    choices = audited.loc[audited.animal_response.isin([0, 1])].copy().reset_index(drop=True)
    if not choices.goCue_start_time.is_monotonic_increasing or choices.stored_trial_index.duplicated().any():
        raise ValueError('Expected unique chronological behavioral trials')
    if horizon < 1:
        raise ValueError('History length must be positive')
    side = choices.animal_response.where(choices.usable)
    reward = choices.rewarded.where(choices.usable & choices.rewarded.isin([0, 1]))
    features = pd.DataFrame({'trial_index': choices.stored_trial_index,
                            'cue_time_s': choices.goCue_start_time,
                            'usable': choices.usable})
    features['current_choice'] = side.map({0: 'Left', 1: 'Right'})
    features['current_outcome'] = reward.map({0: 'Omission', 1: 'Reward'})
    features['current_condition'] = features.current_choice + ' · ' + features.current_outcome
    for prefix, shift in [('previous', 1), ('next', -1)]:
        for suffix in ['choice', 'outcome', 'condition']:
            features[f'{prefix}_{suffix}'] = features[f'current_{suffix}'].shift(shift)
        adjacent = side.shift(shift)
        features[f'{prefix}_stay_switch'] = pd.Series(np.where(side.eq(adjacent), 'Stay', 'Switch')).where(
            side.notna() & adjacent.notna())
        features[f'{prefix}_trial_index'] = choices.stored_trial_index.shift(shift)
    features['choice_two_ahead'] = features.current_choice.shift(-2)
    features['two_ahead_trial_index'] = choices.stored_trial_index.shift(-2)
    left = side.eq(0).astype(float).where(side.notna())
    features['recent_left_fraction'] = left.shift(1).rolling(horizon, min_periods=horizon).mean()
    features['recent_reward_fraction'] = reward.shift(1).rolling(horizon, min_periods=horizon).mean()
    features['future_left_fraction'] = left.iloc[::-1].shift(1).rolling(horizon, min_periods=horizon).mean().iloc[::-1]
    features['reward_probability_left'] = choices.reward_probabilityL.where(choices.usable)
    features['reward_probability_right'] = choices.reward_probabilityR.where(choices.usable)
    features['recording_minute'] = choices.goCue_start_time / 60

    # Histories contain only outcomes already observed before the current cue.
    latest = choices.outcome_time.shift(1).rolling(horizon, min_periods=horizon).max()
    if (features.recent_reward_fraction.notna() & latest.ge(choices.goCue_start_time)).any():
        raise ValueError('A prior outcome occurred after the current cue')
    return features


def draw(points, features, cfg, output):
    panels = {
        'current_task': [
            ('current_choice', 'Current choice', CHOICE_COLORS),
            ('current_outcome', 'Current outcome', OUTCOME_COLORS),
            ('current_condition', 'Current choice × outcome', CONDITION_COLORS),
            ('reward_probability_left', 'Scheduled reward probability · left', PROBABILITY_COLORS),
            ('reward_probability_right', 'Scheduled reward probability · right', PROBABILITY_COLORS),
            ('recording_minute', 'Recording time (min)', None)],
        'recent_history': [
            ('previous_choice', 'Previous choice', CHOICE_COLORS),
            ('previous_outcome', 'Previous outcome', OUTCOME_COLORS),
            ('previous_condition', 'Previous choice × outcome', CONDITION_COLORS),
            ('previous_stay_switch', 'Current choice vs previous · stay/switch', SWITCH_COLORS),
            ('recent_left_fraction', f'Left fraction · preceding {cfg.history_trials} choices', None),
            ('recent_reward_fraction', f'Reward fraction · preceding {cfg.history_trials} choices', None)],
        'future_choices': [
            ('next_choice', 'Next choice', CHOICE_COLORS),
            ('next_outcome', 'Next outcome', OUTCOME_COLORS),
            ('next_condition', 'Next choice × outcome', CONDITION_COLORS),
            ('next_stay_switch', 'Next choice vs current · stay/switch', SWITCH_COLORS),
            ('choice_two_ahead', 'Choice two trials ahead', CHOICE_COLORS),
            ('future_left_fraction', f'Left fraction · next {cfg.history_trials} choices', None)],
    }
    titles = {'current_task': 'Current task', 'recent_history': 'Recent history', 'future_choices': 'Future choices'}
    frame = points[['unit_id', 'trial_index', 'umap_1', 'umap_2']].merge(
        features, on='trial_index', how='left', validate='many_to_one', sort=False)
    if len(frame) != len(points) or frame.cue_time_s.isna().any():
        raise ValueError('Some plotted points lack matching behavioral metadata')
    np.testing.assert_array_equal(frame[['umap_1', 'umap_2']], points[['umap_1', 'umap_2']])
    frame = frame.sample(frac=1, random_state=int(cfg.seed))
    xy = frame[['umap_1', 'umap_2']].to_numpy()
    low, high = xy.min(0), xy.max(0)
    padding = (high-low)*.04
    time_norm = Normalize(points.recording_minute.min(), points.recording_minute.max())
    left_cmap = LinearSegmentedColormap.from_list('left_fraction', ['#d55e00', '#f4f4f4', '#0072b2'])
    coverage = []
    for name, fields in panels.items():
        fig = plt.figure(figsize=(19, 12))
        grid = fig.add_gridspec(2, 3, left=.035, right=.985, bottom=.12, top=.87, hspace=.27, wspace=.13)
        for cell, (field, title, palette) in zip(grid, fields):
            inner = cell.subgridspec(2, 1, height_ratios=[.14, 1], hspace=.25)
            header, ax = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
            header.set_title(title, fontsize=14, pad=12)
            valid = frame[field].notna().to_numpy()
            ax.scatter(*xy[~valid].T, c='#d3d3d3', s=2, linewidths=0)
            if palette is not None:
                if not frame.loc[valid, field].isin(palette).all():
                    raise ValueError(f'Unexpected task categories in {field}')
                header.axis('off')
                ax.scatter(*xy[valid].T, c=frame.loc[valid, field].map(palette), s=2, linewidths=0, alpha=.8)
                handles = [Line2D([], [], marker='o', linestyle='', color=color, label=str(label))
                           for label, color in palette.items()]
                header.legend(handles=handles, loc='center', frameon=False, fontsize=11,
                              ncol=2 if palette is CONDITION_COLORS else len(palette))
            else:
                cmap = left_cmap if field.endswith('left_fraction') else matplotlib.colormaps['viridis']
                norm = time_norm if field == 'recording_minute' else Normalize(0, 1)
                scatter = ax.scatter(*xy[valid].T, c=frame.loc[valid, field], s=2, linewidths=0, cmap=cmap, norm=norm)
                bar = fig.colorbar(scatter, cax=header, orientation='horizontal')
                bar.ax.tick_params(labelsize=10)
                if field != 'recording_minute':
                    bar.set_ticks([0, .5, 1])
            ax.set(xlim=(low[0]-padding[0], high[0]+padding[0]), ylim=(low[1]-padding[1], high[1]+padding[1]),
                   xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
            if not valid.all():
                ax.text(.02, .02, f'{valid.mean():.1%} labeled', transform=ax.transAxes, fontsize=9)
            trial_values = frame.drop_duplicates('trial_index')[field]
            coverage.append(dict(figure=name, feature=field, points_labeled=int(valid.sum()),
                                 points_total=len(frame), trials_labeled=int(trial_values.notna().sum()),
                                 trials_total=len(trial_values)))
        fig.suptitle(f'December 10 · {titles[name]} · UMAP', fontsize=24, y=.975)
        fig.text(.5, .937, f'NuCLR with onset/offset inputs · {len(frame):,} neuron–trial points · '
                 f'{frame.unit_id.nunique()} neurons · {frame.trial_index.nunique()} trials', ha='center', fontsize=14)
        footer = 'One point = one neuron on one trial; no embedding averaging. Exact same UMAP coordinates and point sample in all figures.\n'
        if name == 'current_task':
            footer += 'Cue window −0.5 to +3 s. Reward probabilities are scheduled task values, not measured reward frequencies.\n'
        else:
            footer += f'Previous/next refer to choice trials in the full session; no-response trials excluded. Fractions require all {cfg.history_trials} trials.\n'
        footer += 'Gray = unavailable or ambiguous label. '
        if name == 'future_choices':
            footer += 'Future labels describe associations; these plots do not test prediction.'
        elif name == 'recent_history':
            footer += 'History excludes the current trial. Ambiguous choice trials retain their positions in the sequence.'
        else:
            footer += 'Training-session visualization; bout onset/offset information was supplied to the encoder.'
        fig.text(.035, .04, footer, fontsize=10.5, linespacing=1.6)
        path = output/f'umap_{name}.png'
        fig.savefig(path, dpi=180, facecolor='white')
        plt.close(fig)
        print(path, flush=True)
    pd.DataFrame(coverage).to_csv(output/'label_coverage.csv', index=False)


def draw_outcome(points, features, cfg, output):
    """Show current outcome alone, retaining the original trial-level UMAP coordinates."""
    frame = points[['trial_index', 'umap_1', 'umap_2']].merge(
        features[['trial_index', 'current_outcome']], on='trial_index', how='left', validate='many_to_one')
    if frame.current_outcome.isna().any():
        raise ValueError('Missing current outcome for a plotted trial')
    np.testing.assert_array_equal(frame[['umap_1', 'umap_2']], points[['umap_1', 'umap_2']])
    frame = frame.sample(frac=1, random_state=int(cfg.seed))
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.scatter(frame.umap_1, frame.umap_2, c=frame.current_outcome.map(OUTCOME_COLORS),
               s=3, alpha=.8, linewidths=0)
    ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · Trial–neuron embeddings · Outcome', fontsize=20, y=.975)
    fig.text(.5, .927, 'NuCLR with lick-bout onset/offset inputs · No averaging across trials',
             ha='center', fontsize=12)
    fig.legend(handles=[Line2D([], [], marker='o', linestyle='', color=color, label=label, markersize=8)
                        for label, color in OUTCOME_COLORS.items()],
               loc='upper center', bbox_to_anchor=(.5, .90), ncol=2, frameon=False, fontsize=12)
    fig.subplots_adjust(left=.07, right=.98, top=.82, bottom=.13)
    fig.text(.07, .035, f'Each dot = one neuron on one trial. {len(points):,} displayed points · '
             f'{points.unit_id.nunique()} neurons · {points.trial_index.nunique()} trials.\n'
             'Cue-aligned window: −0.5 to +3 s. Original UMAP coordinates; color shows observed reward or omission.',
             fontsize=10.5, linespacing=1.6)
    path = output/'umap_current_outcome.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(path, flush=True)


def run(cfg, outcome_only=False):
    source, output = Path(cfg.source), Path(cfg.output)
    source_config = OmegaConf.load(source/'config.yaml')
    points = pd.read_csv(source/'coordinates.csv')
    with Recording(cfg.recording) as recording:
        if recording.identity != source_config.source_identity:
            raise ValueError('Recording identity differs from the embedding source')
        audited, _ = audit_trials(recording)
    features = task_features(audited, int(cfg.history_trials))
    matched = features.set_index('trial_index').loc[points.trial_index]
    if not matched.usable.all():
        raise ValueError('Embedding sample includes an audit-invalid trial')
    np.testing.assert_array_equal(matched.current_condition, points.condition)
    np.testing.assert_allclose(matched.recording_minute, points.recording_minute)
    if points.duplicated(['unit_id', 'trial_index']).any() or not np.isfinite(points[['umap_1', 'umap_2']]).all().all():
        raise ValueError('Expected finite, unique neuron–trial UMAP coordinates')
    output.mkdir(parents=True, exist_ok=True)
    features.to_csv(output/'trial_task_features.csv', index=False)
    OmegaConf.save(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True),
        'encoder_signature': str(source_config.encoder_signature),
        'source_identity': str(source_config.source_identity),
        'coordinate_source': str(source/'coordinates.csv'),
        'history_sequence': 'All canonical left/right choice trials; invalid trials retained as missing, no-response trials excluded.',
        'history_window': 'Strictly preceding choice trials; complete valid windows required.',
        'future_window': 'Strictly following choice trials; complete valid windows required.',
        'embedding_pooling': 'None', 'umap_refitted': False}), output/'config.yaml')
    print(f'Coloring {len(points):,} existing points using {len(features)} canonical choice trials.', flush=True)
    if outcome_only:
        draw_outcome(points, features, cfg, output)
    else:
        draw(points, features, cfg, output)
