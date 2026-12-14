"""Fixed Ward groups versus outcome and behaviorally estimated RPE responses."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree
from threadpoolctl import threadpool_limits

from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.reward_expectation import fit_q_learning, q_learning_trajectory


def memberships(run_dir, counts):
    folder = run_dir/'identity_analysis/ward_all_sessions'
    ordered = pd.read_csv(folder/'ward_ordered_units.csv', dtype={'animal': str})
    tree = pd.read_csv(folder/'ward_linkage.csv').to_numpy()
    original = pd.read_csv(run_dir/'identity_analysis/umap_coordinates.csv', dtype={'animal': str})
    keys = ['recording_id', 'source_unit_row']
    order = pd.MultiIndex.from_frame(original[keys]).get_indexer(pd.MultiIndex.from_frame(ordered[keys]))
    if len(order) != len(original) or np.any(order < 0) or len(np.unique(order)) != len(order):
        raise ValueError('Ward leaves do not match the original neuron cohort')
    for count in counts:
        raw = cut_tree(tree, n_clusters=[count]).ravel()[order]
        labels = {label: i+1 for i, label in enumerate(pd.unique(raw))}
        ordered[f'cluster_k{count}'] = [labels[label] for label in raw]
    return ordered


def fit_behavior(trials, cfg, seed):
    ordinary = (trials.animal_response.isin([0, 1]) & trials.rewarded.isin([0, 1]) &
                trials.auto_waterL.eq(0) & trials.auto_waterR.eq(0))
    selected = trials.loc[ordinary].copy()
    choices = selected.animal_response.to_numpy(int)
    rewards = selected.rewarded.to_numpy(float)
    likelihood = selected.usable.to_numpy(bool)
    cutoff = int(len(selected)*(1-cfg.validation_fraction))
    train, test = likelihood.copy(), likelihood.copy()
    train[cutoff:] = False
    test[:cutoff] = False
    if test.sum() < 15:
        raise ValueError('Insufficient trials for chronological behavior validation')
    parameters, fit = fit_q_learning(choices, rewards, likelihood, cfg, seed)
    training_parameters, training_fit = fit_q_learning(choices[:cutoff], rewards[:cutoff],
                                                       train[:cutoff], cfg, seed+1000)
    values = q_learning_trajectory(parameters, choices, rewards, cfg.initial_value)
    held = q_learning_trajectory(training_parameters, choices, rewards, cfg.initial_value)
    bias = (choices[train].sum()+1)/(train.sum()+2)
    previous = np.r_[-1, choices[:-1]]
    transition = np.full(len(choices), bias)
    for side in [0, 1]:
        mask = train & (previous == side)
        transition[previous == side] = (choices[mask].sum()+1)/(mask.sum()+2)
    for name, probability in [('q_learning', held[:, 2]), ('side_bias', np.full(len(choices), bias)),
                               ('previous_choice', transition)]:
        p = np.clip(probability, 1e-12, 1-1e-12)
        loss = -choices*np.log(p)-(1-choices)*np.log1p(-p)
        fit[f'{name}_heldout_log_loss'] = loss[test].mean()
        fit[f'{name}_heldout_accuracy'] = ((p[test] >= .5) == choices[test]).mean()
    fit.update(n_trials=len(selected), n_train=int(train.sum()), n_test=int(test.sum()),
               training_converged_starts=training_fit['n_converged_starts'])
    selected[['q_left', 'q_right', 'p_right', 'rpe']] = values
    selected['q_chosen'] = values[np.arange(len(choices)), choices]
    selected['positive_rpe'] = np.maximum(selected.rpe, 0)
    selected['negative_rpe_magnitude'] = np.maximum(-selected.rpe, 0)
    selected['behavior_validation'] = test
    selected['validation_p_right'] = held[:, 2]
    selected['heldout_fit_rpe'] = held[:, 3]
    np.testing.assert_allclose(selected.rpe, rewards-selected.q_chosen)
    # Altering the current outcome must not change that trial's value or choice probability.
    changed = rewards.copy()
    changed[len(changed)//2:] = 1-changed[len(changed)//2:]
    check = q_learning_trajectory(parameters, choices, changed, cfg.initial_value)
    np.testing.assert_allclose(check[:len(changed)//2+1, :3], values[:len(changed)//2+1, :3])
    return selected, fit


def neural_design(trials, licks, window):
    outcome = trials.outcome_time.to_numpy()
    reward = trials.rewarded.to_numpy(float)
    side = 2*trials.animal_response.to_numpy()-1
    time = trials.goCue_start_time.to_numpy()
    time = (time-time.mean())/max(time.std(), 1)
    reaction = np.log1p(outcome-trials.goCue_start_time.to_numpy())
    lick_rates = [(np.searchsorted(events, outcome+window[1])-np.searchsorted(events, outcome+window[0])) /
                  (window[1]-window[0]) for events in licks]
    common = np.column_stack([np.ones(len(trials)), reward, side, reward*side,
                              time, time**2, time**3, reaction, *lick_rates])
    return dict(outcome=common, signed=np.column_stack([common, trials.rpe]),
                split=np.column_stack([common, trials.positive_rpe, trials.negative_rpe_magnitude]))


def linear_fit(x, y, train, test, ridge_penalty=0):
    mean, scale = x[train].mean(axis=0), x[train].std(axis=0)
    mean[0], scale[0] = 0, 1
    scale[scale < 1e-10] = 1
    z = (x-mean)/scale
    if ridge_penalty:
        penalty = np.eye(x.shape[1])*ridge_penalty
        penalty[0, 0] = 0
        coefficient = np.linalg.solve(z[train].T@z[train]+penalty, z[train].T@y[train])
    else:
        coefficient = np.linalg.lstsq(z[train], y[train], rcond=1e-10)[0]
    return z[test]@coefficient, coefficient/scale


def score_neuron(designs, baseline, response, trials, cfg, ridge_penalty=0):
    n = len(response)
    all_rows = np.arange(n)
    predictions = np.full((n, 3), np.nan)
    train_mean = np.full(n, np.nan)
    matrices = {name: np.column_stack([x, baseline]) for name, x in designs.items()}
    fold_id = np.minimum(np.arange(n)*int(cfg.neural_folds)//n, int(cfg.neural_folds)-1)
    stored = trials.stored_trial_index.to_numpy()
    for fold in range(int(cfg.neural_folds)):
        test = np.flatnonzero(fold_id == fold)
        train = np.flatnonzero((stored < stored[test].min()-cfg.fold_gap_trials) |
                               (stored > stored[test].max()+cfg.fold_gap_trials))
        if len(train) < 30:
            raise ValueError('Insufficient training trials after fold purge')
        train_mean[test] = response[train].mean()
        for col, x in enumerate(matrices.values()):
            predictions[test, col], _ = linear_fit(x, response, train, test, ridge_penalty)
    sse = ((response[:, None]-predictions)**2).sum(axis=0)
    sst = ((response-train_mean)**2).sum()
    sd = response.std()
    scores = dict(response_sd_hz=sd, baseline_rate_hz=baseline.mean(), n_trials=n,
                  n_reward=int(trials.rewarded.sum()), n_omission=int((1-trials.rewarded).sum()))
    for i, name in enumerate(matrices):
        scores[f'{name}_cv_r2'] = 1-sse[i]/sst if sst > 0 else np.nan
    scores['split_gain_cv_r2'] = (sse[0]-sse[2])/sst if sst > 0 else np.nan
    scores['signed_gain_cv_r2'] = (sse[0]-sse[1])/sst if sst > 0 else np.nan
    _, coefficient = linear_fit(matrices['split'], response, all_rows, all_rows)
    # RPE columns precede the neuron-specific pre-cue baseline covariate.
    for name, value in [('positive_rpe_slope', coefficient[-3]),
                         ('negative_rpe_magnitude_slope', coefficient[-2]),
                         ('reward_contrast_at_q_half', coefficient[1]+.5*(coefficient[-3]-coefficient[-2]))]:
        scores[name+'_hz'] = value
        scores[name+'_sd'] = value/sd if sd > 1e-10 else np.nan
    return scores, predictions


def analyze_session(recording, neurons, cfg, seed, cache):
    audited, info = audit_trials(recording)
    audited = audited.loc[audited.stop_time.lt(info['opto_start_s']-3)].copy()
    trials, fit = fit_behavior(audited, cfg.behavior_model, seed)
    origin = recording.info['origin_s']
    licks = [recording.events(f'{side}_lick')-origin for side in ['left', 'right']]
    domains = recording.intervals('behavior', buffer_s=3)-origin
    spikes = [recording.spikes(int(row))-origin for row in neurons.source_unit_row]
    # Verify source row identities, not just the number of units.
    np.testing.assert_array_equal(recording.units.iloc[neurons.source_unit_row].id.astype(str), neurons.id.astype(str))
    all_scores, saved_trials = [], []
    for window in cfg.response_windows:
        start, stop = map(float, window)
        cue = trials.goCue_start_time.to_numpy()
        outcome = trials.outcome_time.to_numpy()
        keep = trials.usable.to_numpy(bool) & (outcome+stop <= trials.stop_time.to_numpy())
        supported = np.zeros(len(trials), bool)
        for left, right in domains:
            supported |= (cue-cfg.baseline_before_cue_s >= left) & (outcome+stop <= right)
        keep &= supported
        local = trials.loc[keep].copy()
        if min(local.rewarded.sum(), (1-local.rewarded).sum()) < cfg.minimum_trials_per_outcome:
            raise ValueError('Insufficient reward or omission trials')
        local['window'] = f'{start:g}_{stop:g}s'
        local['recording_id'] = recording.info['id']
        saved_trials.append(local)
        anchors = local.outcome_time.to_numpy()
        cues = local.goCue_start_time.to_numpy()
        responses = np.column_stack([(np.searchsorted(s, anchors+stop)-np.searchsorted(s, anchors+start))/(stop-start)
                                     for s in spikes])
        baselines = np.column_stack([(np.searchsorted(s, cues)-np.searchsorted(s, cues-cfg.baseline_before_cue_s)) /
                                     cfg.baseline_before_cue_s for s in spikes])
        designs = neural_design(local, licks, [start, stop])
        predictions = []
        for col, (_, neuron) in enumerate(neurons.iterrows()):
            scores, pred = score_neuron(designs, baselines[:, col], responses[:, col], local, cfg)
            scores.update(neuron.to_dict(), window=local.window.iloc[0])
            all_scores.append(scores)
            predictions.append(pred)
        np.savez_compressed(cache/f'{recording.info["id"]}_{start:g}_{stop:g}s.npz',
                            source_unit_row=neurons.source_unit_row.to_numpy(),
                            stored_trial_index=local.stored_trial_index.to_numpy(),
                            response_hz=responses, baseline_hz=baselines,
                            predictions_hz=np.stack(predictions, axis=1))
    trials['recording_id'] = recording.info['id']
    return pd.DataFrame(all_scores), trials, pd.concat(saved_trials), fit


def summarize(scores, fits, members, cfg, output):
    from src.embeddings.cluster_rpe_summary import summarize_clusters, plot_results
    if not (output/'ridge_sensitivity.csv').exists():
        regularization_sensitivity(cfg, output)
    summary = summarize_clusters(scores, cfg, output)
    plot_results(scores, fits, members, summary, cfg, output)


def regularization_sensitivity(cfg, output):
    """Check extra-predictor overfitting with a fixed, shared ridge penalty."""
    # Preserve exact event boundaries when reconstructing half-open lick windows.
    trials = pd.read_csv(output/'neural_trials.csv', float_precision='round_trip')
    rows = []
    for name, session in trials.groupby('recording_id'):
        with Recording(Path(cfg.data_root)/(name+'.h5')) as recording:
            licks = [recording.events(f'{side}_lick')-recording.info['origin_s'] for side in ['left', 'right']]
        for window in cfg.response_windows:
            start, stop = window
            tag = f'{start:g}_{stop:g}s'
            local = session.loc[session.window.eq(tag)]
            with np.load(output/'cache'/f'{name}_{tag}.npz') as saved:
                np.testing.assert_array_equal(saved['stored_trial_index'], local.stored_trial_index)
                designs = neural_design(local, licks, window)
                for col, unit in enumerate(saved['source_unit_row']):
                    score, _ = score_neuron(designs, saved['baseline_hz'][:, col], saved['response_hz'][:, col],
                                             local, cfg, ridge_penalty=cfg.ridge_sensitivity_penalty)
                    rows.append(dict(recording_id=name, source_unit_row=int(unit), window=tag,
                                     penalty=cfg.ridge_sensitivity_penalty,
                                     **{key: value for key, value in score.items() if 'cv_r2' in key}))
    frame = pd.DataFrame(rows)
    frame.to_csv(output/'ridge_sensitivity.csv', index=False)
    print('Fixed-ridge sensitivity, median gains:', flush=True)
    print(frame.groupby('window')[['signed_gain_cv_r2', 'split_gain_cv_r2']].median().to_string(), flush=True)


def run(cfg, summarize_only=False):
    output = Path(cfg.output).resolve()
    if summarize_only:
        summarize(pd.read_csv(output/'neuron_model_scores.csv'), pd.read_csv(output/'behavior_session_fits.csv'),
                  pd.read_csv(output/'cluster_membership.csv'), cfg, output)
        return
    members = memberships(Path(cfg.run_dir), cfg.cluster_sensitivity)
    output.mkdir(parents=True, exist_ok=False)
    cache = output/'cache'
    cache.mkdir()
    OmegaConf.save(cfg, output/'config.yaml', resolve=True)
    members.to_csv(output/'cluster_membership.csv', index=False)
    scores, behavior, trials, fits = [], [], [], []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for number, (name, neurons) in enumerate(members.groupby('recording_id'), 1):
            with Recording(Path(cfg.data_root)/(name+'.h5')) as recording:
                local, behavioral, neural_trials, fit = analyze_session(recording, neurons, cfg, cfg.seed+number, cache)
            fit.update(recording_id=name, animal=str(neurons.animal.iloc[0]))
            scores.append(local)
            behavior.append(behavioral)
            trials.append(neural_trials)
            fits.append(fit)
            pd.concat(scores).to_csv(output/'neuron_model_scores.csv', index=False)
            pd.concat(behavior).to_csv(output/'behavior_trials.csv', index=False)
            pd.concat(trials).to_csv(output/'neural_trials.csv', index=False)
            pd.DataFrame(fits).to_csv(output/'behavior_session_fits.csv', index=False)
            print(f'{number}/11 {name}: {fit["n_trials"]} behavior trials; held-out log loss '
                  f'Q={fit["q_learning_heldout_log_loss"]:.3f}, bias={fit["side_bias_heldout_log_loss"]:.3f}, '
                  f'previous choice={fit["previous_choice_heldout_log_loss"]:.3f}', flush=True)
        summarize(pd.concat(scores), pd.DataFrame(fits), members, cfg, output)
    print(f'Saved {output}', flush=True)
