"""Response-pause onset targets with strictly earlier spike and behavioral observations."""
import numpy as np
import pandas as pd
from aind_dynamic_foraging_models.glm_hmm import build_inputs
from src.data.task import read_trials, selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.session_go_cue_psth import cue_trial_windows
from src.experiments.responses.shape_next_choice_data import temporal_features


def transition_selection(trials, covered_rows, opto_start, cfg):
    responded = trials.animal_response.isin([0, 1])
    valid = (trials.animal_response.isin([0, 1, 2]) & trials.rewarded.isin([0, 1])
             & trials.auto_waterL.eq(0) & trials.auto_waterR.eq(0)
             & trials.goCue_start_time.ge(trials.start_time)
             & trials.goCue_start_time.lt(trials.stop_time))
    valid &= ~responded | (trials.outcome_time.ge(trials.goCue_start_time)
                          & trials.outcome_time.lt(trials.stop_time))
    if 'outcome_precedes_cue' in trials:
        valid &= ~trials.outcome_precedes_cue.astype(bool)
    if opto_start is not None:
        valid &= trials.stop_time < opto_start
    history = valid.copy()
    for lag in range(1, cfg.history_lags + 1):
        history &= valid.shift(lag, fill_value=False)
    next_valid = valid.shift(-1, fill_value=False)
    adjacent = trials.source_trial_row.shift(-1).eq(trials.source_trial_row + 1)
    for lag in range(1, cfg.history_lags + 1):
        history &= trials.source_trial_row.shift(lag).eq(trials.source_trial_row - lag)
    end = trials.goCue_start_time + cfg.window_s[1]
    covered = trials.source_trial_row.isin(covered_rows)
    before_next_cue = end + cfg.next_cue_guard_s < trials.goCue_start_time.shift(-1)
    outcome_observed = trials.outcome_time <= end
    candidate = valid & responded & next_valid & adjacent
    selected = candidate & history & covered & before_next_cue & outcome_observed
    next_ignored = trials.animal_response.shift(-1).eq(2)
    audit = dict(raw_trials=len(trials), candidate_transitions=int(candidate.sum()),
                 candidate_pause_onsets=int((candidate & next_ignored).sum()),
                 after_history=int((candidate & history).sum()),
                 after_observation_window=int((candidate & history & covered & before_next_cue & outcome_observed).sum()),
                 eligible_pause_onsets=int((selected & next_ignored).sum()),
                 excluded_overlap=int((candidate & ~before_next_cue).sum()))
    return np.flatnonzero(selected), audit


def behavior_features(trials, licks, cfg):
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
    features['reaction_time'] = np.log1p((trials.reward_outcome_time - trials.goCue_start_time).clip(lower=0))
    features['outcome_latency'] = trials.outcome_time - trials.goCue_start_time
    features['progress'] = trials.stored_trial_index / len(trials)
    features['progress_squared'] = features['progress'] ** 2
    features['previous_cue_gap'] = np.log1p(trials.goCue_start_time.diff())
    availability = []
    for index in range(len(trials)):
        available = np.zeros(2)
        for trial in trials.iloc[max(0, index - cfg.history_lags):index + 1].itertuples():
            available = 1 - (1 - available) * (1 - np.array([trial.reward_probabilityL, trial.reward_probabilityR]))
            if trial.animal_response in (0, 1):
                available[int(trial.animal_response)] = 0
        availability.append(available.copy())
    features['remaining_availability_left'] = np.asarray(availability)[:, 0]
    features['remaining_availability_right'] = np.asarray(availability)[:, 1]
    cues = trials.goCue_start_time.to_numpy()
    for side, times in licks.items():
        for start, end in [(-.5, 0), (0, 1), (1, 3), (3, 5)]:
            counts = np.searchsorted(times, cues + end) - np.searchsorted(times, cues + start)
            features[f'{side}_licks_{start}_{end}'] = np.log1p(counts)
    return pd.DataFrame(features)


def prepare_recording(rec, cohort, cfg):
    _, units = selected_units(rec, unit_filters=load_unit_filters())
    if set(units.global_unit_id) != set(cohort.global_unit_id):
        raise ValueError('Neural cohort differs from current shared unit eligibility')
    units = units.set_index('global_unit_id').loc[cohort.global_unit_id].reset_index()
    trials = read_trials(rec, 0).reset_index(drop=True)
    edges = np.linspace(*cfg.window_s, round((cfg.window_s[1] - cfg.window_s[0]) / cfg.bin_size_s) + 1)
    covered, _ = cue_trial_windows(rec, edges)
    rows, audit = transition_selection(trials, covered.source_trial_row, rec.opto_start, cfg)
    chosen = trials.iloc[rows].copy()
    chosen['target_choice'] = trials.animal_response.shift(-1).iloc[rows].to_numpy(int)
    chosen['target_nonresponse'] = chosen.target_choice.eq(2).astype(int)
    chosen['next_go_cue'] = trials.goCue_start_time.shift(-1).iloc[rows].to_numpy()
    licks = {name: rec.events(f'{name}_lick') for name in ['left', 'right']}
    behavior = behavior_features(trials, licks, cfg).iloc[rows].astype(float).reset_index(drop=True)
    if not np.isfinite(behavior.to_numpy()).all():
        raise ValueError('Nonfinite current/past behavioral covariates')
    # build_inputs uses only earlier outcomes; row t+1 therefore includes t,
    # never the choice or outcome being predicted on trial t+1.
    choices = trials.animal_response.to_numpy(int)
    rewards = np.where(choices < 2, trials.rewarded, 0).clip(min=0)
    native_inputs = build_inputs(choices, rewards, cfg.toolkit_history_lags)[rows + 1]
    absolute_edges = chosen.goCue_start_time.to_numpy()[:, None] + edges
    counts = np.stack([np.diff(np.searchsorted(rec.spikes(int(unit.source_unit_row)), absolute_edges), axis=1)
                       for unit in units.itertuples()], axis=1)
    shapes, amplitude = temporal_features(counts, cfg.temporal_coefficients)
    activity = np.c_[np.log1p(counts.mean(axis=2) / cfg.bin_size_s), np.log1p(amplitude)]
    audit.update(eligible_units=len(units), eligible_transitions=len(rows),
                 units_without_spikes=int((counts.sum(axis=(0, 2)) == 0).sum()))
    return dict(chosen=chosen.reset_index(drop=True), behavior=behavior, activity=activity,
                shapes=shapes, native_inputs=native_inputs, units=units, audit=audit)

