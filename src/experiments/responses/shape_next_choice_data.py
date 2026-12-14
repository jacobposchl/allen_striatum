"""Original-trial behavior controls and observed population response shapes."""
import numpy as np
import pandas as pd
from scipy.fft import dct
from src.data.task import read_trials, selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.session_go_cue_psth import cue_trial_windows
from src.experiments.responses.dunl_shape_biology import behavioral_labels


def replay_rewards(choices, probabilities, random_numbers):
    """Replay bait accumulation; columns of choices are separate policies."""
    choices = np.asarray(choices)
    if choices.ndim == 1:
        choices = choices[:, None]
    bait = np.zeros((choices.shape[1], 2), dtype=bool)
    rewards = np.zeros(choices.shape, dtype=bool)
    stored_bait = np.zeros((len(choices), 2), dtype=bool)
    for i, choice in enumerate(choices):
        bait |= random_numbers[i] < probabilities[i]
        stored_bait[i] = bait[0]
        responded = np.flatnonzero(np.isin(choice, [0, 1]))
        side = choice[responded].astype(int)
        rewards[i, responded] = bait[responded, side]
        bait[responded, side] = False
    return rewards, stored_bait


def performance(trials, cfg, rng):
    choice = trials.animal_response.to_numpy()
    p = trials[['reward_probabilityL', 'reward_probabilityR']].to_numpy()
    random = trials[['reward_random_number_left', 'reward_random_number_right']].to_numpy()
    if not np.isfinite(np.c_[p, random]).all() or not np.isin(choice, [0, 1, 2]).all():
        raise ValueError('Incomplete task schedule prevents the performance benchmark')
    if (trials[['auto_waterL', 'auto_waterR']].to_numpy() != 0).any():
        raise ValueError('Automatic water needs explicit treatment in reward replay')
    observed, bait = replay_rewards(choice, p, random)
    np.testing.assert_array_equal(bait, trials[['bait_left', 'bait_right']].to_numpy(bool))
    np.testing.assert_array_equal(observed[:, 0], trials.rewarded.to_numpy() == 1)
    simulated = rng.integers(2, size=(len(trials), cfg.random_policy_repeats))
    simulated[choice == 2] = 2
    rewards, _ = replay_rewards(simulated, p, random)
    random_yield = rewards.sum(axis=0)
    responded = np.isin(choice, [0, 1])
    both = responded[1:] & responded[:-1]
    return dict(total_trials=len(trials), response_fraction=responded.mean(),
                reward_fraction=observed.mean(), right_fraction=choice[responded].mean(),
                switch_fraction=(choice[1:][both] != choice[:-1][both]).mean(),
                random_policy_reward_fraction=random_yield.mean() / len(trials),
                reward_vs_random_ratio=observed.sum() / random_yield.mean(),
                reward_vs_random_low=observed.sum() / np.quantile(random_yield, .975),
                reward_vs_random_high=observed.sum() / np.quantile(random_yield, .025))


def temporal_features(counts, coefficients):
    """Remove mean and amplitude per unit/trial, using a fixed low-pass DCT basis."""
    transformed = dct(counts.astype(float), type=2, norm='ortho', axis=-1)[..., 1:coefficients + 1]
    amplitude = np.linalg.norm(transformed, axis=-1)
    shapes = np.divide(transformed, amplitude[..., None], out=np.zeros_like(transformed),
                       where=amplitude[..., None] > 1e-10)
    return shapes.reshape(len(counts), -1), amplitude


def prepare_recording(rec, cohort, cfg, rng):
    _, units = selected_units(rec, unit_filters=load_unit_filters())
    if set(units.global_unit_id) != set(cohort.global_unit_id):
        raise ValueError('Current eligibility differs from the original response-shape cohort')
    units = units.set_index('global_unit_id').loc[cohort.global_unit_id].reset_index()
    trials = behavioral_labels(read_trials(rec, 0)).reset_index(drop=True)
    if not np.all(np.diff(trials.source_trial_row) == 1):
        raise ValueError('Missing original trial rows: cannot infer adjacent next choices')
    perf = performance(trials, cfg, rng)
    edges = np.arange(round(np.diff(cfg.window_s).item() / cfg.bin_size_s) + 1) * cfg.bin_size_s
    edges += cfg.window_s[0]
    covered, _ = cue_trial_windows(rec, edges)
    next_cue = trials.goCue_start_time.shift(-1)
    valid = trials.condition.isin(['Reward', 'Omission', 'No response'])
    history_valid = valid.copy()
    for lag in range(1, cfg.history_lags + 1):
        history_valid &= valid.shift(lag, fill_value=False)
    current = trials.condition.isin(['Reward', 'Omission'])
    next_response = current.shift(-1, fill_value=False)
    window_ok = trials.goCue_start_time + edges[-1] + cfg.next_cue_guard_s < next_cue
    window_ok &= trials.source_trial_row.isin(covered.source_trial_row)
    if rec.opto_start is not None:
        window_ok &= trials.goCue_start_time + edges[-1] < rec.opto_start
        window_ok &= trials.reward_outcome_time.shift(-1) < rec.opto_start
    # Outcome has occurred by the end of the neural observation window.
    selected = current & next_response & history_valid & window_ok
    rows = np.flatnonzero(selected)
    chosen = trials.iloc[rows].copy()
    chosen['target_right'] = trials.animal_response.shift(-1).iloc[rows].to_numpy(int)
    chosen['target_switch'] = (chosen.target_right != chosen.animal_response).astype(int)
    side = trials.animal_response.map({0: -1., 1: 1., 2: 0.})
    reward = trials.rewarded.where(trials.animal_response.isin([0, 1]), 0).clip(lower=0)
    features = {}
    for lag in range(cfg.history_lags + 1):
        features[f'choice_lag{lag}'] = side.shift(lag)
        features[f'reward_lag{lag}'] = reward.shift(lag)
        features[f'choice_reward_lag{lag}'] = (side * reward).shift(lag)
        features[f'no_response_lag{lag}'] = trials.animal_response.eq(2).shift(lag)
    features['probability_left'] = trials.reward_probabilityL
    features['probability_right'] = trials.reward_probabilityR
    features['reaction_time'] = np.log1p(trials.reaction_time_s.clip(lower=0))
    features['outcome_latency'] = trials.outcome_time - trials.goCue_start_time
    features['progress'] = trials.source_trial_row / len(trials)
    features['progress_squared'] = features['progress'] ** 2
    features['previous_cue_gap'] = np.log1p(trials.goCue_start_time.diff())
    # Accumulated programmed availability is a task covariate, not subjective expectation.
    availability = []
    for i in range(len(trials)):
        available = np.zeros(2)
        # Truncate to the same finite history used by cross-validation purging.
        for trial in trials.iloc[max(0, i - cfg.history_lags):i + 1].itertuples():
            available = 1 - (1 - available) * (1 - np.array([trial.reward_probabilityL, trial.reward_probabilityR]))
            if trial.animal_response in (0, 1):
                available[int(trial.animal_response)] = 0
        availability.append(available.copy())
    features['remaining_availability_left'] = np.array(availability)[:, 0]
    features['remaining_availability_right'] = np.array(availability)[:, 1]
    cues = trials.goCue_start_time.to_numpy()
    for name in ['left', 'right']:
        licks = rec.events(f'{name}_lick')
        for start, end in [(-.5, 0), (0, 1), (1, 3), (3, 5)]:
            count = np.searchsorted(licks, cues + end) - np.searchsorted(licks, cues + start)
            features[f'{name}_licks_{start}_{end}'] = np.log1p(count)
    behavior = pd.DataFrame(features).iloc[rows].astype(float)
    if not np.isfinite(behavior.to_numpy()).all():
        raise ValueError('Nonfinite behavioral covariates')
    absolute_edges = chosen.goCue_start_time.to_numpy()[:, None] + edges
    counts = np.stack([np.diff(np.searchsorted(rec.spikes(int(unit.source_unit_row)), absolute_edges), axis=1)
                       for unit in units.itertuples()], axis=1)
    shapes, amplitude = temporal_features(counts, cfg.temporal_coefficients)
    # Include modulation amplitude in the rate control, so normalized shape must add timing information.
    activity = np.c_[np.log1p(counts.mean(axis=2) / cfg.bin_size_s), np.log1p(amplitude)]
    audit = dict(eligible_units=len(units), eligible_transitions=len(rows),
                 responded_current=int(current.sum()), both_responded=int((current & next_response).sum()),
                 after_valid_history=int((current & next_response & history_valid).sum()),
                 units_without_spikes=int((counts.sum(axis=(0, 2)) == 0).sum()))
    return chosen, behavior, activity, shapes, perf, audit
