"""Task-response heterogeneity in all sorted CP/ACB units, independent of NuCLR."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.data.recording import Recording
from src.embeddings.cluster_rpe import linear_fit


FEATURES = ['positive_rpe', 'negative_rpe_magnitude', 'reward_minus_omission',
            'contra_minus_ipsi_reward', 'contra_minus_ipsi_omission']
MODEL_COLUMNS = dict(controls=[0, 2, 6, 7, 8, 9, 10, 11, 12],
                     outcome=[0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12],
                     split=list(range(13)), no_choice=[0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                     no_interaction=[0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12])


def response_design(trials, licks, hemisphere, window, baseline):
    """Effect coding: reward ±1/2 and contra +1/2 versus ipsi −1/2."""
    ipsi_choice = 0 if hemisphere == 'Left' else 1
    if hemisphere not in ('Left', 'Right'):
        raise ValueError('Hemisphere is required for ipsilateral/contralateral interpretation')
    reward = trials.rewarded.to_numpy(float)-.5
    side = np.where(trials.animal_response.to_numpy() == ipsi_choice, -.5, .5)
    outcome = trials.outcome_time.to_numpy()
    time = trials.goCue_start_time.to_numpy()
    time = (time-time.mean())/max(time.std(), 1)
    reaction = np.log1p(outcome-trials.goCue_start_time.to_numpy())
    lick_rates = [(np.searchsorted(events, outcome+window[1])-np.searchsorted(events, outcome+window[0])) /
                  (window[1]-window[0]) for events in licks]
    return np.column_stack([np.ones(len(trials)), reward, side, reward*side,
                            trials.positive_rpe, trials.negative_rpe_magnitude,
                            time, time**2, time**3, reaction, *lick_rates, baseline])


def coefficient_features(coefficient):
    """Full contrasts at Qchosen=.5, with outcome averaged equally over sides."""
    return np.array([coefficient[4], coefficient[5],
                     coefficient[1]+.5*(coefficient[4]-coefficient[5]),
                     coefficient[2]+.5*coefficient[3], coefficient[2]-.5*coefficient[3]])


def split_trials(trials, cfg, seed):
    rng = np.random.default_rng(seed)
    blocks = trials.stored_trial_index.to_numpy()//int(cfg.split_block_trials)
    unique = np.unique(blocks)
    condition = 2*trials.animal_response.to_numpy(int)+trials.rewarded.to_numpy(int)
    masks = []
    for _ in range(cfg.split_repeats):
        for attempt in range(1000):
            chosen = rng.permutation(unique)[:len(unique)//2]
            mask = np.isin(blocks, chosen)
            if all(np.bincount(condition[part], minlength=4).min() >= 3 for part in [mask, ~mask]):
                masks.append(mask)
                break
        else:
            raise ValueError('Cannot construct trial-block halves with support for all four conditions')
    return np.array(masks)


def fit_unit(x, y, trials, masks, cfg):
    n = len(y)
    all_rows = np.arange(n)
    sd = y.std()
    if sd < 1e-10:
        return np.full(5, np.nan), np.full((cfg.split_repeats, 2, 5), np.nan), {}, np.full((n, 6), np.nan)
    _, coefficient = linear_fit(x, y, all_rows, all_rows, cfg.ridge_penalty)
    features = coefficient_features(coefficient)
    halves = np.empty((cfg.split_repeats, 2, 5))
    for repeat, mask in enumerate(masks):
        for half, keep in enumerate([mask, ~mask]):
            _, fitted = linear_fit(x, y, np.flatnonzero(keep), np.empty(0, int), cfg.ridge_penalty)
            halves[repeat, half] = coefficient_features(fitted)/sd
    matrices = {name: x[:, columns] for name, columns in MODEL_COLUMNS.items()}
    matrices['signed'] = np.column_stack([x[:, MODEL_COLUMNS['outcome']], x[:, 4]-x[:, 5]])
    predicted = np.full((n, len(matrices)), np.nan)
    mean = np.full(n, np.nan)
    fold_ids = np.minimum(all_rows*cfg.neural_folds//n, cfg.neural_folds-1)
    trial_id = trials.stored_trial_index.to_numpy()
    for fold in range(cfg.neural_folds):
        test = np.flatnonzero(fold_ids == fold)
        train = np.flatnonzero((trial_id < trial_id[test].min()-cfg.fold_gap_trials) |
                               (trial_id > trial_id[test].max()+cfg.fold_gap_trials))
        mean[test] = y[train].mean()
        for column, design in enumerate(matrices.values()):
            predicted[test, column], _ = linear_fit(design, y, train, test, cfg.ridge_penalty)
    denominator = ((y-mean)**2).sum()
    scores = {name: 1-((y-predicted[:, i])**2).sum()/denominator for i, name in enumerate(matrices)}
    scores.update(rpe_gain=scores['split']-scores['outcome'], choice_gain=scores['split']-scores['no_choice'],
                  interaction_gain=scores['split']-scores['no_interaction'],
                  outcome_gain=scores['outcome']-scores['controls'], signed_gain=scores['signed']-scores['outcome'])
    return features, halves, scores, predicted


def extract(cfg, output):
    source = Path(cfg.behavior_source)
    behavior = pd.read_csv(source/'neural_trials.csv', float_precision='round_trip')
    all_units, all_scores, all_features, all_halves, all_support = [], [], [], [], []
    for session_index, (name, session) in enumerate(behavior.groupby('recording_id')):
        with Recording(Path(cfg.data_root)/(name+'.h5')) as recording:
            units = recording.units
            units = units.loc[units.ccf_acronym.isin(cfg.regions)&units.decoder_label.isin(cfg.sorting)].copy()
            units['recording_id'] = name
            units['hemisphere'] = np.where(units.ccf_ml < cfg.ccf_ml_midline_um, 'Left', 'Right')
            units.loc[~np.isfinite(units.ccf_ml) | units.ccf_ml.eq(cfg.ccf_ml_midline_um), 'hemisphere'] = 'Unknown'
            if units.hemisphere.eq('Unknown').any():
                raise ValueError('Unknown hemisphere requires an explicit exclusion or separate side-agnostic analysis')
            units = units.reset_index(drop=True)
            origin = recording.info['origin_s']
            licks = [recording.events(f'{side}_lick')-origin for side in ['left', 'right']]
            spikes = [recording.spikes(int(i))-origin for i in units.source_unit_row]
            intervals = recording.intervals('behavior', buffer_s=3)-origin
            total_duration = np.diff(intervals, axis=1).sum()
            units['behavior_rate_hz'] = [sum(np.searchsorted(s, stop)-np.searchsorted(s, start)
                                              for start, stop in intervals)/total_duration for s in spikes]
            features = np.full((len(units), len(cfg.response_windows)*5), np.nan)
            halves = np.full((cfg.split_repeats, 2, len(units), len(cfg.response_windows)*5), np.nan)
            for wi, window in enumerate(cfg.response_windows):
                start, stop = window
                tag = f'{start:g}_{stop:g}s'
                trials = session.loc[session.window.eq(tag)].copy()
                if not trials.usable.all() or trials.empty:
                    raise ValueError('Require audited usable trials in each response window')
                support = trials.groupby(['animal_response', 'rewarded']).size()
                supported = len(support) == 4 and support.min() >= cfg.minimum_trials_per_choice_outcome
                all_support.append(dict(recording_id=name, window=tag, trials=len(trials),
                                        left_omission=int(support.get((0, 0), 0)), left_reward=int(support.get((0, 1), 0)),
                                        right_omission=int(support.get((1, 0), 0)), right_reward=int(support.get((1, 1), 0)),
                                        eligible=supported))
                masks = split_trials(trials, cfg, cfg.seed+session_index)
                anchors, cues = trials.outcome_time.to_numpy(), trials.goCue_start_time.to_numpy()
                responses = np.column_stack([(np.searchsorted(s, anchors+stop)-np.searchsorted(s, anchors+start))/(stop-start)
                                             for s in spikes])
                baselines = np.column_stack([(np.searchsorted(s, cues)-np.searchsorted(s, cues-cfg.baseline_before_cue_s)) /
                                            cfg.baseline_before_cue_s for s in spikes])
                predictions = np.full((*responses.shape, 6), np.nan)
                for col, neuron in units.iterrows():
                    x = response_design(trials, licks, neuron.hemisphere, window, baselines[:, col])
                    fitted, split, cv, predicted = fit_unit(x, responses[:, col], trials, masks, cfg)
                    sd = responses[:, col].std()
                    features[col, wi*5:(wi+1)*5] = fitted/sd if sd > 1e-10 else np.nan
                    halves[:, :, col, wi*5:(wi+1)*5] = split
                    predictions[:, col] = predicted
                    row = dict(recording_id=name, source_unit_row=neuron.source_unit_row, id=neuron.id,
                               window=tag, response_sd_hz=sd, baseline_rate_hz=baselines[:, col].mean(),
                               eligible=supported and sd > 1e-10, **{key+'_cv_r2': value for key, value in cv.items()})
                    for feature, hz in zip(FEATURES, fitted):
                        row[feature+'_hz'] = hz
                        row[feature+'_sd'] = hz/sd if sd > 1e-10 else np.nan
                    ipsi = trials.animal_response.to_numpy() == (0 if neuron.hemisphere == 'Left' else 1)
                    for side, side_mask in [('ipsi', ipsi), ('contra', ~ipsi)]:
                        for reward, label in [(0, 'omission'), (1, 'reward')]:
                            keep = side_mask & trials.rewarded.eq(reward).to_numpy()
                            row[f'{side}_{label}_rate_hz'] = responses[keep, col].mean()
                            row[f'{side}_{label}_baseline_change_hz'] = (responses[keep, col]-baselines[keep, col]).mean()
                    all_scores.append(row)
                np.savez_compressed(output/'cache'/f'{name}_{tag}.npz', response_hz=responses, baseline_hz=baselines,
                                    predictions_hz=predictions, source_unit_row=units.source_unit_row.to_numpy(),
                                    stored_trial_index=trials.stored_trial_index.to_numpy(), split_masks=masks)
            all_units.append(units)
            all_features.append(features)
            all_halves.append(halves)
        print(f'{session_index+1}/11: {name}: {len(units)} units; response models and trial-block splits complete', flush=True)
    units = pd.concat(all_units, ignore_index=True)
    scores = pd.DataFrame(all_scores)
    units.to_csv(output/'units.csv', index=False)
    scores.to_csv(output/'neuron_response_scores.csv', index=False)
    pd.DataFrame(all_support).to_csv(output/'trial_support.csv', index=False)
    names = [f'{feature}_{start:g}_{stop:g}s' for start, stop in cfg.response_windows for feature in FEATURES]
    np.savez_compressed(output/'cache/response_features.npz', features=np.concatenate(all_features),
                        halves=np.concatenate(all_halves, axis=2), feature_names=np.array(names))


def run(cfg, summarize_only=False):
    output = Path(cfg.output).resolve()
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        if not summarize_only:
            output.mkdir(parents=True, exist_ok=False)
            (output/'cache').mkdir()
            OmegaConf.save(cfg, output/'config.yaml', resolve=True)
            extract(cfg, output)
        from src.experiments.tuning.reward_response_clustering import summarize
        from src.experiments.tuning.reward_response_plots import plot
        summarize(cfg, output)
        plot(cfg, output)
    print(f'Saved {output}', flush=True)
