"""Matched permutation tests of eight-kernel usage with equal animal weighting."""
import hashlib

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import false_discovery_control

from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.task import read_trials
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.dunl_interleaved_search import fingerprint
from src.experiments.responses.dunl_kernel_occupancy_stats import matched_usage
from src.experiments.responses.dunl_shape_biology import behavioral_labels


def outcome_recording(amplitude, reward, strata, permutations, rng):
    """Overlap-weight condition means within strata; shared trial shuffles for all units."""
    n_units, n_trials, n_kernels = amplitude.shape
    positive = np.zeros((permutations+1, n_trials))
    negative = np.zeros_like(positive)
    total_weight = 0.
    used = np.zeros(n_trials, bool)
    for stratum in np.unique(strata):
        rows = np.flatnonzero(strata == stratum)
        labels = reward[rows]
        n_positive, n_negative = int(labels.sum()), int((~labels).sum())
        if min(n_positive, n_negative) == 0:
            continue
        assignments = rng.permuted(np.tile(labels, (permutations+1, 1)), axis=1)
        assignments[0] = labels
        weight = n_positive*n_negative/len(rows)
        positive[:, rows] = assignments*(weight/n_positive)
        negative[:, rows] = (~assignments)*(weight/n_negative)
        total_weight += weight
        used[rows] = True
    if total_weight == 0:
        raise ValueError('No reward/omission overlap within trial strata')
    positive /= total_weight
    negative /= total_weight
    flat = amplitude.transpose(0, 2, 1).reshape(-1, n_trials)
    effects = np.empty((n_units, permutations+1, n_kernels))
    observed_positive, observed_negative = None, None
    for start in range(0, permutations+1, 256):
        stop = min(start+256, permutations+1)
        conditions = []
        for weights in [positive, negative]:
            means = (flat@weights[start:stop].T).reshape(n_units, n_kernels, -1).transpose(0, 2, 1)
            total = means.sum(axis=-1, keepdims=True)
            conditions.append(np.divide(means, total, out=np.full_like(means, np.nan), where=total > 0))
        effects[:, start:stop] = conditions[0]-conditions[1]
        if start == 0:
            observed_positive, observed_negative = conditions[0][:, 0], conditions[1][:, 0]
    eligible = np.isfinite(effects).all(axis=(1, 2))
    if not eligible.any():
        raise ValueError('No units have estimable usage for every allowed shuffle')
    return (effects[eligible].mean(axis=0), observed_positive[eligible].mean(axis=0),
            observed_negative[eligible].mean(axis=0), eligible, used)


def outcome_tests(units, meta, amplitude, cfg, source_cfg):
    recordings, audit = [], []
    rng = np.random.default_rng(cfg.seed)
    for recording, group in units.groupby('recording_file'):
        with Recording(resolve(source_cfg.recording_root)/(recording+'.h5')) as rec:
            behavior = behavioral_labels(read_trials(rec, 0.)).set_index('source_trial_row')
        rows = meta[(meta.recording_file == recording) & meta.condition.isin(['Reward', 'Omission'])]
        trials = np.sort(rows.source_trial_row.unique())
        behavior = behavior.loc[trials]
        lookup = rows.pivot(index='unit_index', columns='source_trial_row', values='cache_row').reindex(
            index=group.unit_index, columns=trials)
        if lookup.isna().any().any():
            raise ValueError('Simultaneous units must share the same test trials')
        trial_amplitude = amplitude[lookup.to_numpy(dtype=int)]
        reward = behavior.condition.eq('Reward').to_numpy()
        if behavior[['choice', 'chosen_reward_probability']].isna().any().any():
            raise ValueError('Missing outcome-matching covariates')
        strata = pd.factorize(pd.MultiIndex.from_arrays([trials//cfg.trial_block_size,
            behavior.choice, behavior.chosen_reward_probability]))[0]
        effects, positive, negative, eligible, used = outcome_recording(
            trial_amplitude, reward, strata, cfg.permutations, rng)
        record = dict(animal=int(group.animal.iloc[0]), recording_file=recording,
            effects=effects, positive=positive, negative=negative)
        recordings.append(record)
        audit.append(dict(animal=record['animal'], recording_file=recording, units=len(group),
            eligible_units=int(eligible.sum()), reward_trials=int(reward.sum()), omission_trials=int((~reward).sum()),
            matched_reward_trials=int((used & reward).sum()), matched_omission_trials=int((used & ~reward).sum()),
            exchangeable_strata=int(len(np.unique(strata[used])))))
    animals = []
    for animal in sorted({r['animal'] for r in recordings}):
        local = [r for r in recordings if r['animal'] == animal]
        animals.append(dict(animal=animal, **{name: np.mean([r[name] for r in local], axis=0)
            for name in ['effects', 'positive', 'negative']}))
    effects, positive, negative = [np.mean([r[name] for r in animals], axis=0)
                                   for name in ['effects', 'positive', 'negative']]
    p = (1+(np.abs(effects[1:]) >= np.abs(effects[0])-1e-12).sum(axis=0))/(cfg.permutations+1)
    distance = .5*np.abs(effects).sum(axis=1)
    comparison, control = 'Reward minus omission', 'choice + probability + trial block'
    base = dict(comparison=comparison, control=control, animals=len(animals), recordings=len(recordings),
        positive_units=sum(r['eligible_units'] for r in audit), negative_units=sum(r['eligible_units'] for r in audit))
    kernels = pd.DataFrame(dict(kernel=np.arange(1, amplitude.shape[1]+1), positive_share_pct=100*positive,
        negative_share_pct=100*negative, difference_pp=100*effects[0], permutation_p=p, **base))
    global_ = dict(**base, profile_distance_pp=100*distance[0],
        permutation_p=(1+(distance[1:] >= distance[0]-1e-12).sum())/(cfg.permutations+1),
        null_mean_distance_pp=100*distance[1:].mean())
    animal_rows = pd.DataFrame([dict(animal=r['animal'], kernel=k+1, comparison=comparison,
        control=control, positive_share_pct=100*r['positive'][k], negative_share_pct=100*r['negative'][k],
        difference_pp=100*r['effects'][0, k]) for r in animals for k in range(amplitude.shape[1])])
    return kernels, global_, animal_rows, pd.DataFrame(audit)


def run(cfg):
    require_compute()
    source, output = resolve(cfg.source), resolve(cfg.output)
    saved = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(saved.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Fitted model differs from current filters')
    original = OmegaConf.load(resolve(saved.visualization.source)/'config.yaml')
    original_cfg = OmegaConf.create({k: v for k, v in OmegaConf.to_container(original).items() if k != 'resolved'})
    if fingerprint(original_cfg, original.resolved.source_config) != saved.resolved.fingerprint:
        raise ValueError('Model data or source code changed')
    units = pd.read_csv(source/'neuron_summary.csv')
    full_units = pd.read_csv(source/'units.csv')
    if not unit_filter_mask(full_units, cfg.unit_filters).all():
        raise ValueError('Cohort no longer satisfies shared eligibility')
    np.testing.assert_array_equal(units.global_unit_id, full_units.global_unit_id)
    usage = pd.read_csv(source/'unit_kernel_usage.csv').pivot(index='unit_index', columns='kernel', values='usage_share')
    np.testing.assert_array_equal(units.unit_index, usage.index)
    output.mkdir(parents=True, exist_ok=True)
    kernels, globals_, animals, strata = [], [], [], []
    for field, positive, negative, adjustment in [('ccf_acronym', 'CP', 'ACB', 'label'),
                                                 ('label', 'D1', 'D2', 'ccf_acronym')]:
        for rate_match in [False, True]:
            print(f'Testing {positive} versus {negative}, rate matched={rate_match}', flush=True)
            result = matched_usage(units, usage.to_numpy(), field, positive, negative, adjustment, cfg, rate_match)
            kernels.append(result[0]); globals_.append(result[1]); animals.append(result[2]); strata.append(result[3])
    model_hash = hashlib.sha256((source/'model.pt').read_bytes()).hexdigest()
    meta = pd.read_csv(resolve(cfg.distributions)/'test_trial_annotations.csv')
    with np.load(resolve(cfg.cache)) as cached:
        if str(cached['model_sha256']) != model_hash:
            raise ValueError('Usage cache belongs to a different model')
        np.testing.assert_array_equal(meta.unit_index, cached['unit_index'])
        np.testing.assert_array_equal(meta.source_trial_row, cached['source_trial_row'])
        amplitude = cached['contribution_rms'].astype(float)
    meta['cache_row'] = np.arange(len(meta))
    print('Testing outcomes with shared within-recording trial permutations.', flush=True)
    result = outcome_tests(units, meta, amplitude, cfg, saved.resolved.source_config)
    kernels.append(result[0]); globals_.append(result[1]); animals.append(result[2])
    result[3].to_csv(output/'outcome_matching_audit.csv', index=False)
    table, global_table = pd.concat(kernels, ignore_index=True), pd.DataFrame(globals_)
    table['fdr_q'] = false_discovery_control(table.permutation_p.to_numpy())
    order = np.argsort(global_table.permutation_p.to_numpy())
    adjusted = np.minimum(1, np.maximum.accumulate(global_table.permutation_p.to_numpy()[order]*(len(order)-np.arange(len(order)))))
    global_table.loc[order, 'holm_p'] = adjusted
    table.to_csv(output/'kernel_tests.csv', index=False)
    global_table.to_csv(output/'global_tests.csv', index=False)
    pd.concat(animals, ignore_index=True).to_csv(output/'animal_effects.csv', index=False)
    pd.concat(strata, ignore_index=True).to_csv(output/'neuron_matching_audit.csv', index=False)
    cfg.resolved = dict(model_sha256=model_hash, source_fingerprint=saved.resolved.fingerprint,
        units=len(units), model=OmegaConf.to_container(saved.resolved.selected),
        region='Permute region within recording and cell label; sensitivity adds within-stratum firing-rate tertiles',
        cell_type='Permute D1/D2 within recording and region; sensitivity adds within-stratum firing-rate tertiles',
        outcome='Permute reward/omission within recording, original 20-trial block, chosen side, and chosen reward probability; share assignments across simultaneous neurons',
        outcome_estimator='Overlap-weighted mean kernel RMS within outcome, then normalize within neuron; retain identical estimable neurons in observed and every shuffled comparison',
        weighting='Equal neurons within recording for outcome; overlap-weighted strata for anatomy/cell type; equal recordings within animal; equal animals',
        multiplicity='BH FDR jointly over 40 kernel tests; Holm over five global profile tests',
        interpretation='Conditional associations in four sampled animals; exploratory after observing distributions; full-window component strength, not latency or causal effects')
    OmegaConf.save(cfg, output/'config.yaml')
    print(global_table.to_string(index=False), flush=True)
    print('Significant kernel contrasts:\n'+table[table.fdr_q < .05].to_string(index=False), flush=True)
