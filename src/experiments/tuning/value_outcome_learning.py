"""Run independent behavior fitting followed by linked single-neuron tests."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.tuning.choice_bout_duration import bh_adjust
from src.experiments.tuning.value_learning_behavior import fit_behavior
from src.experiments.tuning.value_learning_neural import analyze_encoding, analyze_next_choice


def edges_for(window, width):
    count = round((window[1]-window[0])/width)
    if count < 1 or not np.isclose(count*width, window[1]-window[0]):
        raise ValueError('Bin width must divide the analysis window')
    return np.linspace(window[0], window[1], count+1)


def analysis_anchors(trials, cfg):
    """Resolve requested event alignments while retaining original task timestamps."""
    pre_name = cfg.get('pre_anchor', 'before_choice_outcome')
    post_name = cfg.get('post_anchor', 'outcome')
    if pre_name not in ('before_choice_outcome', 'go_cue') or post_name not in ('outcome', 'choice'):
        raise ValueError('Unsupported pre/post event alignment')
    before = (trials.goCue_start_time if pre_name == 'go_cue' else
              np.minimum(trials.choice_time, trials.outcome_time))
    after = trials.choice_time if post_name == 'choice' else trials.outcome_time
    return before, after


def speed_covariates(recording, anchors, edges):
    if not recording.has_signal('speed', domain='behavior'):
        return np.column_stack([np.zeros(len(anchors)), np.ones(len(anchors))]), 'unavailable'
    timestamps, values = recording.signal('speed', domain='behavior')
    timestamps = timestamps-float(recording.info['origin_s'])
    values = np.abs(np.asarray(values).reshape(-1))
    valid = np.isfinite(values)
    timestamps, values = timestamps[valid], values[valid]
    low = np.searchsorted(timestamps, anchors+edges[0])
    high = np.searchsorted(timestamps, anchors+edges[-1])
    counts = high-low
    cumulative = np.r_[0., np.cumsum(values)]
    means = np.divide(cumulative[high]-cumulative[low], counts,
                      out=np.zeros(len(anchors)), where=counts > 0)
    return np.column_stack([np.log1p(means), counts == 0]), f'{int((counts > 0).sum())}/{len(anchors)} windows'


def extract(recording, cfg, seed):
    trials, _ = audit_trials(recording)
    trials, behavior_fit = fit_behavior(trials.reset_index(drop=True), cfg, seed)
    origin = float(recording.info['origin_s'])
    bounds = recording.intervals('behavior')-origin
    pre_edges = edges_for(cfg.pre_window_s, float(cfg.bin_size_s))
    post_edges = edges_for(cfg.post_window_s, float(cfg.bin_size_s))
    trials['pre_anchor_s'], trials['onset_s'] = analysis_anchors(trials, cfg)
    trials['reaction_s'] = trials.choice_time-trials.goCue_start_time
    # The next cue is taken from ALL recorded trials, including nonresponses.
    next_cue = trials.goCue_start_time.shift(-1).fillna(np.inf)
    next_choice = trials.animal_response.shift(-1)
    next_usable = trials.usable.shift(-1, fill_value=False)
    trials['next_choice'] = next_choice
    trials['next_transition_eligible'] = (trials.usable & next_usable &
                                          trials.animal_response.isin([0, 1]) & next_choice.isin([0, 1]))
    trials['neural_eligible'] = trials.usable & trials.animal_response.isin([0, 1]) & trials.neural_partition
    coverage = np.zeros(len(trials), bool)
    low = np.minimum(trials.pre_anchor_s+pre_edges[0], trials.goCue_start_time+cfg.baseline_from_cue_s[0])
    high = trials.onset_s+post_edges[-1]
    for a, b in bounds:
        coverage |= (low >= a) & (high <= b)
    trials['neural_eligible'] &= coverage & high.le(next_cue) & trials.reaction_s.ge(0)
    selected = trials.loc[trials.neural_eligible].reset_index(drop=True)
    _, units = selected_units(recording, cfg.regions, unit_filters=cfg.unit_filters)
    before = selected.pre_anchor_s.to_numpy()
    after = selected.onset_s.to_numpy()
    pre_licks, post_licks = [], []
    for side in ['left', 'right']:
        events = recording.events(side+'_lick')-origin
        pre_licks.append(np.diff(np.searchsorted(events, before[:, None]+pre_edges, side='left'), axis=1))
        post_licks.append(np.diff(np.searchsorted(events, after[:, None]+post_edges, side='left'), axis=1))
    pre_speed, pre_speed_status = speed_covariates(recording, before, pre_edges)
    post_speed, post_speed_status = speed_covariates(recording, after, post_edges)
    arrays = dict(pre_centers=(pre_edges[:-1]+pre_edges[1:])/2,
                  post_centers=(post_edges[:-1]+post_edges[1:])/2,
                  pre_behavior=np.column_stack([np.sqrt(np.column_stack(pre_licks)), pre_speed]),
                  post_behavior=np.column_stack([np.sqrt(np.column_stack(post_licks)), post_speed,
                                                  np.sqrt(np.column_stack([x.sum(1) for x in pre_licks]))]),
                  next_behavior=np.column_stack([np.sqrt(np.column_stack([x.sum(1) for x in pre_licks+post_licks])),
                                                  pre_speed, post_speed]))
    arrays['pre_counts'] = np.zeros((len(selected), len(units), len(pre_edges)-1), np.int32)
    arrays['post_counts'] = np.zeros((len(selected), len(units), len(post_edges)-1), np.int32)
    arrays['baseline_counts'] = np.zeros((len(selected), len(units)), np.int32)
    baseline_edges = selected.goCue_start_time.to_numpy()[:, None]+np.asarray(cfg.baseline_from_cue_s)
    for j, unit in enumerate(units.itertuples()):
        spikes = recording.spikes(int(unit.source_unit_row))-origin
        arrays['pre_counts'][:, j] = np.diff(np.searchsorted(spikes, before[:, None]+pre_edges, side='left'), axis=1)
        arrays['post_counts'][:, j] = np.diff(np.searchsorted(spikes, after[:, None]+post_edges, side='left'), axis=1)
        arrays['baseline_counts'][:, j] = np.diff(np.searchsorted(spikes, baseline_edges, side='left'), axis=1).ravel()
    arrays['unit_id'] = units.id.to_numpy()
    arrays['stored_trial_index'] = selected.stored_trial_index.to_numpy()
    behavior_fit.update(pre_speed_coverage=pre_speed_status, post_speed_coverage=post_speed_status,
                        neural_trials=len(selected), neural_reward_trials=int(selected.rewarded.eq(1).sum()),
                        neural_omission_trials=int(selected.rewarded.eq(0).sum()), selected_units=len(units),
                        source_identity=recording.identity)
    return trials, units, arrays, behavior_fit


def run(cfg, from_cache=False, plot_only=False):
    from src.experiments.tuning.value_learning_plots import plot_results
    cfg = OmegaConf.merge({'pre_anchor': 'before_choice_outcome', 'post_anchor': 'outcome'}, cfg,
                          {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    output = resolve(cfg.output)
    if plot_only:
        summarize_rpe_candidates(output)
        plot_results(output, cfg)
        return
    output.mkdir(parents=True, exist_ok=True)
    cache = output/'cache'
    cache.mkdir(exist_ok=True)
    if from_cache:
        saved_cfg = OmegaConf.load(output/'config.yaml')
        extraction_keys = ['recording_root', 'regions', 'unit_filters',
                           'behavior_training_fraction', 'behavior_starts', 'behavior_iterations',
                           'initial_value', 'history_lags', 'pre_window_s', 'post_window_s',
                           'pre_anchor', 'post_anchor',
                           'baseline_from_cue_s', 'bin_size_s', 'seed']
        if any(saved_cfg.get(key) != cfg[key] for key in extraction_keys):
            raise ValueError('Cached extraction settings differ; rerun without --from-cache')
    OmegaConf.save(cfg, output/'config.yaml')
    results, coefficients, fits, inventories, next_predictions = [], [], [], [], []
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise ValueError('No source recordings')
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for k, path in enumerate(paths):
            name = path.stem
            local_cache = cache/name
            local_cache.mkdir(exist_ok=True)
            print(f'{k+1}/{len(paths)} {name}: behavior fit and extraction', flush=True)
            if from_cache:
                trials = pd.read_csv(local_cache/'trials.csv', float_precision='round_trip')
                units = pd.read_csv(local_cache/'units.csv')
                fit = pd.read_csv(local_cache/'behavior_fit.csv').iloc[0].to_dict()
                with np.load(local_cache/'responses.npz') as saved:
                    arrays = dict(saved)
                with Recording(path) as recording:
                    if recording.identity != fit['source_identity']:
                        raise ValueError('Source recording identity changed; re-extract the data')
                    _, current = selected_units(recording, cfg.regions, unit_filters=cfg.unit_filters)
                    if current.global_unit_id.tolist() != units.global_unit_id.tolist():
                        raise ValueError('Cached unit eligibility changed; re-extract the data')
            else:
                with Recording(path) as recording:
                    trials, units, arrays, fit = extract(recording, cfg, int(cfg.seed)+k)
                    fit['session'] = f"{recording.info['animal']} · {recording.info['session'][:10]}"
                trials.to_csv(local_cache/'trials.csv', index=False)
                units.to_csv(local_cache/'units.csv', index=False)
                pd.DataFrame([fit]).to_csv(local_cache/'behavior_fit.csv', index=False)
                np.savez_compressed(local_cache/'responses.npz', **arrays)
            fit['recording'] = name
            fits.append(fit)
            selected = trials.loc[trials.neural_eligible].reset_index(drop=True)
            np.testing.assert_array_equal(arrays['stored_trial_index'], selected.stored_trial_index)
            np.testing.assert_array_equal(arrays['unit_id'], units.id)
            observed_duration = (cfg.pre_window_s[1]-cfg.pre_window_s[0] +
                                 cfg.post_window_s[1]-cfg.post_window_s[0])
            units['mean_analysis_rate_hz'] = (arrays['pre_counts'].sum((0, 2))+
                                              arrays['post_counts'].sum((0, 2)))/len(selected)/observed_duration
            units['encoding_activity_eligible'] = units.mean_analysis_rate_hz >= cfg.minimum_mean_rate_hz
            units.to_csv(local_cache/'units.csv', index=False)
            print(f"  Q held-out loss {fit['q_sticky_log_loss']:.3f}; history {fit['five_trial_history_log_loss']:.3f}; "
                  f'{len(selected)} neural trials, {len(units)} units', flush=True)
            if len(selected) < cfg.minimum_trials or min(selected.rewarded.eq(0).sum(), selected.rewarded.eq(1).sum()) < cfg.minimum_outcome_trials:
                inventories.append(dict(session=fit['session'], status='insufficient_encoding_trials', transitions=0))
                continue
            rng = np.random.default_rng(int(cfg.seed)+1000+k)
            encoded, coef, saved_predictions = analyze_encoding(selected, units, arrays, cfg, rng)
            np.savez_compressed(local_cache/'post_encoding_predictions.npz', **saved_predictions)
            print(f'  Encoding tested {encoded.unit_id.nunique()} units; testing next choice', flush=True)
            next_result, next_prediction, inventory = analyze_next_choice(selected, units, arrays, cfg, rng)
            for frame in [encoded, coef, next_result, next_prediction]:
                frame['session'] = fit['session']
                frame['recording'] = name
            results.extend([encoded, next_result])
            coefficients.append(coef)
            next_predictions.append(next_prediction)
            inventories.append(dict(session=fit['session'], **inventory))
            # Incremental saves make long runs inspectable and recoverable.
            pd.concat(results, ignore_index=True).to_csv(output/'neuron_tests.csv', index=False)
            pd.DataFrame(fits).to_csv(output/'behavior_validation.csv', index=False)
            pd.DataFrame(inventories).to_csv(output/'next_choice_sessions.csv', index=False)
        frame = pd.concat(results, ignore_index=True)
        # One FDR family across all units, sessions, and four encoding tests.
        # Next-choice diagnostics form a separately identified exploratory family.
        frame['q_value'] = np.nan
        for family in [frame.test.isin(['pre_action', 'pre_value', 'post_outcome', 'post_expectation']), frame.test.eq('next_choice')]:
            frame.loc[family, 'q_value'] = bh_adjust(frame.loc[family, 'p_value'].to_numpy())
        frame['significant'] = frame.q_value < cfg.fdr
        frame['supported'] = frame.significant & frame.cv_gain.gt(0)
        frame.to_csv(output/'neuron_tests.csv', index=False)
        pd.concat(coefficients, ignore_index=True).to_csv(output/'outcome_expectation_coefficients.csv', index=False)
        pd.concat(next_predictions, ignore_index=True).to_csv(output/'next_choice_predictions.csv', index=False)
        summary = frame.groupby(['session', 'test']).agg(tested=('p_value', 'count'),
                        significant=('significant', 'sum'), supported=('supported', 'sum'), median_cv_gain=('cv_gain', 'median')).reset_index()
        summary.to_csv(output/'session_summary.csv', index=False)
    summarize_rpe_candidates(output)
    plot_results(output, cfg)
    print(frame.loc[frame.test.ne('rpe_comparison')].groupby('test').agg(tested=('p_value', 'count'), significant=('significant', 'sum'),
                                    supported=('supported', 'sum')).to_string(), flush=True)
    print(f'Saved {output}', flush=True)


def summarize_rpe_candidates(output):
    """Screen compatibility with the RPE constraint; this is not an equivalence test."""
    tests = pd.read_csv(output/'neuron_tests.csv')
    coefficients = pd.read_csv(output/'outcome_expectation_coefficients.csv')
    keys = ['session', 'unit_id']
    expectation = tests.loc[tests.test.eq('post_expectation'), keys+['q_value', 'supported']]
    models = tests.loc[tests.test.eq('rpe_comparison'), keys+['region', 'cv_gain', 'unrestricted_gain_over_rpe']]
    models = models.merge(expectation, on=keys, validate='one_to_one').rename(
        columns={'cv_gain': 'rpe_gain_over_outcome', 'supported': 'expectation_supported', 'q_value': 'expectation_q_value'})
    rows = []
    for (session, unit_id), part in coefficients.groupby(keys):
        row = dict(session=session, unit_id=unit_id)
        for side, sign in [('left', -1), ('right', 1)]:
            interaction = part.reward_q_interaction+sign*part.side_reward_q_interaction
            reward = (part.reward_coefficient+sign*part.side_reward_coefficient+.5*interaction).to_numpy()
            omission = (part.q_coefficient+sign*part.side_q_coefficient).to_numpy()
            rewarded = omission+interaction.to_numpy()
            for outcome, slope in [('omission', omission), ('reward', rewarded)]:
                denom = np.linalg.norm(reward)*np.linalg.norm(slope)
                row[f'{side}_{outcome}_expectation_cosine'] = float(reward@slope/denom) if denom > 1e-12 else np.nan
        rows.append(row)
    models = models.merge(pd.DataFrame(rows), on=keys, validate='one_to_one')
    cosines = [name for name in models if name.endswith('_expectation_cosine')]
    models['rpe_compatible_candidate'] = (models.expectation_supported & models.rpe_gain_over_outcome.gt(0) &
                                          models[cosines].lt(0).all(axis=1))
    models.to_csv(output/'rpe_compatibility.csv', index=False)
