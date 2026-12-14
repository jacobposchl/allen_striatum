"""Choice-bout variance and duration effects on 35-bin single-trial profiles.

Shape is each trial's bin counts divided by its total window count. Silent
trials have no defined shape. Nuisances include choice, cubic session time,
choice-by-time, cue-to-bout latency, and log spike count and its square.
The added predictor is log1p(duration in seconds). One omnibus score test per
unit/outcome uses a restricted wild bootstrap, with a shared Rademacher sign
within consecutive ten-trial blocks. BH correction pools all unit/outcome tests.
Interleaved chronological blocks measure held-out prediction over the nuisance fit.
"""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units


def choice_bouts(recording, cfg):
    trials, _ = audit_trials(recording)
    origin = float(recording.info['origin_s'])
    contacts = np.sort(np.r_[recording.events('left_lick'), recording.events('right_lick')]) - origin
    if not len(contacts) or not np.isfinite(contacts).all():
        raise ValueError('Expected finite lick timestamps')
    gap = float(cfg.bout_gap_s)
    response_window = getattr(cfg, 'window_s', None)
    starts = np.r_[0, np.flatnonzero(np.diff(contacts) > gap) + 1]
    ends = np.r_[starts[1:] - 1, len(contacts) - 1]
    bounds = recording.intervals('behavior') - origin
    cues = np.sort(trials.goCue_start_time.dropna().to_numpy())
    rows = []
    for trial in trials.itertuples():
        row = dict(stored_trial_index=trial.stored_trial_index, trial_id=trial.id,
                   choice_side=trial.animal_response, rewarded=trial.rewarded,
                   cue_s=trial.goCue_start_time, choice_s=trial.choice_time,
                   status=trial.exclusion_reason or 'no_response')
        if trial.usable and trial.animal_response in (0, 1):
            index = int(np.searchsorted(contacts, trial.choice_time))
            if index == len(contacts) or abs(contacts[index] - trial.choice_time) > 1e-8:
                raise ValueError('Choice lick does not match the source stream')
            bout = int(np.searchsorted(starts, index, side='right') - 1)
            onset, offset = contacts[starts[bout]], contacts[ends[bout]]
            next_index = np.searchsorted(cues, trial.goCue_start_time, side='right')
            next_cue = cues[next_index] if next_index < len(cues) else np.inf
            complete = any(onset-gap >= low and offset+gap <= high for low, high in bounds)
            status = ('incomplete_bout' if not complete else 'crosses_next_cue'
                      if offset >= next_cue else 'included')
            row.update(bout_id=bout, onset_s=onset, offset_s=offset,
                       duration_s=offset-onset, lick_count=int(ends[bout]-starts[bout]+1),
                       onset_from_cue_s=onset-trial.goCue_start_time,
                       starts_before_cue=bool(onset < trial.goCue_start_time),
                       outcome='reward' if trial.rewarded else 'omission', status=status)
            if response_window is not None:
                response_complete = any(onset+response_window[0] >= low and
                                        onset+response_window[1] <= high for low, high in bounds)
                row['neural_eligible'] = bool(response_complete and onset+response_window[1] <= next_cue)
        rows.append(row)
    table = pd.DataFrame(rows)
    # A long bout can contain choices from multiple trials; exclude every copy.
    duplicate = table.bout_id.notna() & table.bout_id.duplicated(keep=False)
    table.loc[duplicate & table.status.eq('included'), 'status'] = 'shared_across_trials'
    return table


def variance_summary(trials, cfg, rng):
    rows = []
    for (session, outcome), part in trials.loc[trials.status.eq('included')].groupby(['session', 'outcome']):
        values = part.duration_s.to_numpy()
        blocks = part.stored_trial_index.to_numpy() // int(cfg.dependence_block_trials)
        groups = [values[blocks == b] for b in np.unique(blocks)]
        samples = np.empty(int(cfg.bootstrap_samples))
        for i in range(len(samples)):
            sample = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
            samples[i] = np.var(sample, ddof=1) if len(sample) > 1 else np.nan
        lower, upper = np.nanquantile(samples, [.025, .975])
        rows.append(dict(session=session, outcome=outcome, trials=len(values),
                         mean_s=values.mean(), median_s=np.median(values),
                         variance_s2=np.var(values, ddof=1), sd_s=np.std(values, ddof=1),
                         variance_lower_s2=lower, variance_upper_s2=upper,
                         q25_s=np.quantile(values, .25), q75_s=np.quantile(values, .75),
                         maximum_s=values.max(), single_lick_trials=int((values == 0).sum())))
    return pd.DataFrame(rows)


def nuisance_design(trials, totals):
    time = trials.onset_s.to_numpy(float)
    time = (time - time.mean()) / max(time.std(), 1)
    side = trials.choice_side.to_numpy(float)
    latency = trials.onset_from_cue_s.to_numpy(float)
    latency = np.sign(latency) * np.log1p(abs(latency))
    log_count = np.log1p(totals)
    log_count -= log_count.mean()
    return np.column_stack([np.ones(len(time)), side, time, time**2, time**3,
                            side*time, latency, log_count, log_count**2])


def residualize(design, values):
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def shape_score_test(shape, duration, nuisance, blocks, null_samples, rng):
    """Cluster wild score bootstrap under the nuisance-only null, with HC2."""
    x = residualize(nuisance, duration)
    y = residualize(nuisance, shape)
    energy, xx = np.sum(y*y), x @ x
    if energy <= 1e-12 or xx <= 1e-12:
        return np.nan, np.nan
    score = x @ y
    partial_r2 = float((score @ score) / xx / energy)
    leverage = np.sum(nuisance * np.linalg.pinv(nuisance).T, axis=1)
    contributions = x[:, None] * y / np.sqrt(np.maximum(1-leverage[:, None], .05))
    unique, inverse = np.unique(blocks, return_inverse=True)
    cluster_scores = np.zeros((len(unique), shape.shape[1]))
    np.add.at(cluster_scores, inverse, contributions)
    observed = score @ score
    exceed = 0
    for start in range(0, int(null_samples), 2000):
        size = min(2000, int(null_samples)-start)
        signs = rng.choice([-1., 1.], size=(size, len(unique)))
        null = signs @ cluster_scores
        exceed += np.count_nonzero(np.sum(null*null, axis=1) >= observed)
    return partial_r2, (exceed+1)/(int(null_samples)+1)


def crossvalidated_effect(shape, duration, nuisance, onsets, folds, window_s, blocks=None):
    if blocks is None:
        blocks = np.arange(len(shape)) // 10
    baseline_sse = full_sse = 0.
    records = []
    for fold in range(int(folds)):
        test = np.flatnonzero(blocks % int(folds) == fold)
        if not len(test):
            return np.nan, []
        # Distribute whole trial blocks across folds to avoid polynomial time
        # extrapolation, and purge overlapping windows at every test boundary.
        overlap = ((onsets[:, None]+window_s[1] > onsets[test][None, :]+window_s[0]) &
                   (onsets[:, None]+window_s[0] < onsets[test][None, :]+window_s[1]))
        train = np.flatnonzero(~overlap.any(axis=1))
        if len(train) <= nuisance.shape[1]+5:
            return np.nan, []
        full = np.column_stack([nuisance, duration])
        base_prediction = nuisance[test] @ np.linalg.lstsq(nuisance[train], shape[train], rcond=None)[0]
        prediction = full[test] @ np.linalg.lstsq(full[train], shape[train], rcond=None)[0]
        base = np.sum((shape[test]-base_prediction)**2)
        error = np.sum((shape[test]-prediction)**2)
        baseline_sse += base
        full_sse += error
        records.append(dict(fold=fold, train_trials=len(train), test_trials=len(test),
                            baseline_sse=base, full_sse=error))
    return 1-full_sse/baseline_sse if baseline_sse > 0 else np.nan, records


def bh_adjust(pvalues):
    p = np.asarray(pvalues, float)
    result = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    adjusted = p[order]*len(order)/np.arange(1, len(order)+1)
    result[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return result


def analyze_neurons(counts, trials, units, cfg, rng):
    records, folds = [], []
    span = float(cfg.window_s[1]-cfg.window_s[0])
    for outcome in ['reward', 'omission']:
        mask = trials.outcome.eq(outcome).to_numpy()
        part = trials.loc[mask].reset_index(drop=True)
        for i, unit in enumerate(units.itertuples()):
            values = counts[mask, i].astype(float)
            totals = values.sum(1)
            active = totals > 0
            row = dict(unit_id=unit.id, global_unit_id=unit.global_unit_id,
                       region=unit.ccf_acronym, label=unit.label, outcome=outcome,
                       available_trials=len(part), active_trials=int(active.sum()),
                       mean_rate_hz=totals.mean()/span if len(totals) else np.nan,
                       status='tested')
            if (active.sum() < cfg.minimum_trials or active.mean() < cfg.minimum_active_fraction
                    or row['mean_rate_hz'] < cfg.minimum_mean_rate_hz):
                row['status'] = 'insufficient_activity_or_trials'
            else:
                selected = part.loc[active].reset_index(drop=True)
                blocks = selected.stored_trial_index.to_numpy() // int(cfg.dependence_block_trials)
                row['blocks'] = len(np.unique(blocks))
                if row['blocks'] < cfg.minimum_blocks or selected.duration_s.nunique() < 5:
                    row['status'] = 'insufficient_blocks_or_duration_variation'
                else:
                    shape = values[active]/totals[active, None]
                    duration = np.log1p(selected.duration_s.to_numpy())
                    nuisance = nuisance_design(selected, totals[active])
                    partial, p = shape_score_test(shape, duration, nuisance, blocks, cfg.null_samples, rng)
                    cv, fold_records = crossvalidated_effect(shape, duration, nuisance,
                                                             selected.onset_s.to_numpy(), cfg.folds, cfg.window_s, blocks)
                    row.update(partial_r2=partial, p_value=p, cv_incremental_r2=cv)
                    for record in fold_records:
                        folds.append(dict(unit_id=unit.id, outcome=outcome, **record))
            records.append(row)
    return pd.DataFrame(records), pd.DataFrame(folds)


def run(cfg, plot_only=False):
    from src.experiments.tuning.choice_bout_duration_plots import plot_results
    output = resolve(cfg.output)
    if plot_only:
        plot_results(output, cfg)
        return
    gap, width = float(cfg.bout_gap_s), float(cfg.bin_size_s)
    start, stop = map(float, cfg.window_s)
    if gap <= 0 or width <= 0 or not start < 0 < stop or not np.isclose((stop-start)/width, round((stop-start)/width)):
        raise ValueError('Invalid bout gap or bin edges')
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise ValueError('No recordings found')
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    OmegaConf.save(cfg, output/'config.yaml')
    rng = np.random.default_rng(int(cfg.seed))
    edges = np.linspace(start, stop, round((stop-start)/width)+1)
    all_trials, all_units, all_metrics, all_folds, inventory = [], [], [], [], []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for path in paths:
            with Recording(path) as recording:
                session = f"{recording.info['animal']} · {recording.info['session'][:10]}"
                print(f'{session}: reading choice bouts', flush=True)
                trials = choice_bouts(recording, cfg)
                trials['session'] = session
                _, units = selected_units(recording, cfg.regions, cfg.sorting)
                if cfg.require_default_qc:
                    units = units.loc[units.default_qc.eq(True).fillna(False)].reset_index(drop=True)
                units['session'] = session
                events = trials.loc[trials.status.eq('included') & trials.neural_eligible.eq(True)].reset_index(drop=True)
                counts = np.empty((len(events), len(units), len(edges)-1), dtype=np.int32)
                absolute_edges = events.onset_s.to_numpy()[:, None]+edges+float(recording.info['origin_s'])
                for j, unit in enumerate(units.itertuples()):
                    counts[:, j] = np.diff(np.searchsorted(recording.spikes(int(unit.source_unit_row)), absolute_edges, side='left'), axis=1)
                cache_name = path.stem+'.npz'
                np.savez_compressed(output/'cache'/cache_name, counts=counts, edges_s=edges,
                                    stored_trial_index=events.stored_trial_index.to_numpy(), unit_id=units.id.to_numpy())
                inventory.append(dict(session=session, source=str(path), source_identity=recording.identity,
                                      total_trials=len(trials), included_bouts=int(trials.status.eq('included').sum()),
                                      neural_bouts=len(events), selected_units=len(units), cache=cache_name))
            print(f'{session}: {len(events)} neural bouts, {len(units)} single units', flush=True)
            metrics, folds = analyze_neurons(counts, events, units, cfg, rng)
            metrics['session'] = session
            folds['session'] = session
            all_trials.append(trials)
            all_units.append(units)
            all_metrics.append(metrics)
            all_folds.append(folds)
        trials = pd.concat(all_trials, ignore_index=True)
        summary = variance_summary(trials, cfg, rng)
        metrics = pd.concat(all_metrics, ignore_index=True)
        metrics['q_value'] = bh_adjust(metrics.p_value)
        metrics['significant'] = metrics.q_value < float(cfg.fdr)
        trials.to_csv(output/'trial_bouts.csv', index=False)
        summary.to_csv(output/'session_duration_variance.csv', index=False)
        pd.concat(all_units, ignore_index=True).to_csv(output/'units.csv', index=False)
        metrics.to_csv(output/'neuron_shape_associations.csv', index=False)
        pd.concat(all_folds, ignore_index=True).to_csv(output/'heldout_folds.csv', index=False)
        pd.DataFrame(inventory).to_csv(output/'recordings.csv', index=False)
    plot_results(output, cfg)
    print(summary.to_string(index=False), flush=True)
    print(metrics.groupby('outcome').agg(tested=('p_value', 'count'), significant=('significant', 'sum')).to_string(), flush=True)
    print(f'Saved {output}', flush=True)
