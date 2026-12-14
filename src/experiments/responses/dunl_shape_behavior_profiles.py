"""Identify overlapping behavioral associations of within-neuron response shapes."""
import hashlib
import time

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import false_discovery_control

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.dunl_direction_behavior import behavior_table
from src.experiments.responses.dunl_interleaved_search import fingerprint
from src.experiments.responses.dunl_shape_states import normalize_shapes
from src.experiments.responses.dunl_shape_behavior_model import (
    GROUPS, FEATURES, design, local_permutations, partial_curve_test, cross_validate,
)


def support(data, minimum):
    responding = data.condition.isin(['Reward', 'Omission'])
    counts = data.condition.value_counts()
    return {
        'Response': min(int((~responding).sum()), int(responding.sum())) >= minimum,
        'Choice': data.loc[responding, 'choice'].value_counts().reindex(['Left', 'Right'], fill_value=0).min() >= minimum,
        'Outcome': counts.reindex(['Reward', 'Omission'], fill_value=0).min() >= minimum,
        'Latency': responding.sum() >= 20 and data.loc[responding, 'reaction_time_s'].nunique() >= 5,
        'Licking': data.lick_centroid_s.nunique() >= 5,
        'All behavior': True,
    }


def run(cfg):
    require_compute()
    started = time.monotonic()
    source, output = resolve(cfg.source), resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    saved = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(saved.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Model eligibility differs from current shared filters')
    original = OmegaConf.load(resolve(saved.visualization.source)/'config.yaml')
    original_cfg = OmegaConf.create({k: v for k, v in OmegaConf.to_container(original).items() if k != 'resolved'})
    if fingerprint(original_cfg, original.resolved.source_config) != saved.resolved.fingerprint:
        raise ValueError('Original data or model source changed since fitting')
    units = pd.read_csv(source/'units.csv')
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('Cached units do not satisfy shared eligibility')
    model_hash = hashlib.sha256((source/'model.pt').read_bytes()).hexdigest()
    flexibility_cfg = OmegaConf.load(source/'shape_flexibility'/'config.yaml')
    if flexibility_cfg.resolved.model_sha256 != model_hash:
        raise ValueError('Shape validity annotations belong to another fitted model')
    meta = pd.read_csv(source/'shape_flexibility'/'test_trials.csv')
    with np.load(resolve(cfg.reconstructions)) as cached:
        if str(cached['model_sha256']) != model_hash:
            raise ValueError('Reconstruction cache is from another model')
        np.testing.assert_array_equal(meta.unit_index, cached['unit_index'])
        np.testing.assert_array_equal(meta.source_trial_row, cached['source_trial_row'])
        shapes, norm = normalize_shapes(cached['rates'])
        times = cached['times']
    meta['cache_row'] = np.arange(len(meta))
    behavior = behavior_table(cfg, units)
    data = meta.merge(behavior, on=['recording_file', 'source_trial_row'],
                      validate='many_to_one', suffixes=('', '_behavior'))
    np.testing.assert_allclose(data.goCue_start_time, data.goCue_start_time_behavior)
    np.testing.assert_array_equal(data.condition, data.condition_behavior)
    data['eligible'] = (data.shape_defined & (norm > 1e-7) &
        data.condition.isin(['Reward', 'Omission', 'No response']) &
        (data.next_cue_s.ge(5) | data.next_cue_s.isna()))
    data['eligible'] &= np.isfinite(data[['no_response', 'reward', 'right_choice', 'chosen_probability',
        'log_reaction_time', 'log_licks_0_1', 'log_licks_1_3', 'log_licks_3_5', 'lick_centroid_s']]).all(axis=1)
    data.drop(columns=[c for c in data if c.endswith('_behavior')]).to_csv(output/'test_trials.csv', index=False)
    rng = np.random.default_rng(cfg.seed)
    keys, folds = {}, {}
    for recording, group in data.groupby('recording_file'):
        maximum = int(group.source_trial_row.max())+1
        keys[recording] = rng.random((maximum, cfg.permutations))
        folds[recording] = rng.random((maximum//cfg.cv_block_trials+1, cfg.cv_repeats))
    tests, records = [], []
    all_behavior = [FEATURES.index(n) for names in GROUPS.values() for n in names]
    groups = {group: [FEATURES.index(n) for n in names] for group, names in GROUPS.items()}
    groups['All behavior'] = all_behavior
    print(f'Explaining shapes: {len(units)} neurons, {cfg.permutations} local residual permutations.', flush=True)
    for i, unit in enumerate(units.itertuples()):
        selected = data[data.unit_index.eq(unit.unit_index) & data.eligible].sort_values('source_trial_row')
        record = dict(unit_index=unit.unit_index, trials=len(selected),
                      response_trials=int(selected.condition.ne('No response').sum()))
        if len(selected) >= cfg.minimum_trials:
            x = design(selected)
            y = shapes[selected.cache_row.to_numpy()].astype(float)
            trial_rows = selected.source_trial_row.to_numpy(int)
            permutations = local_permutations(trial_rows, keys[unit.recording_file], cfg.permutation_block_trials)
            supported = support(selected, cfg.minimum_category_trials)
            for group, columns in groups.items():
                effect, p = (partial_curve_test(y, x, columns, permutations)
                             if supported[group] else (np.nan, np.nan))
                tests.append(dict(unit_index=unit.unit_index, factor=group,
                    partial_r2=effect, permutation_p=p, supported=bool(supported[group])))
            record.update(cross_validate(y, x, trial_rows, folds[unit.recording_file], cfg))
        records.append(record)
        if (i+1) % 50 == 0 or i == 0:
            print(f'{i+1}/{len(units)} neurons; {(time.monotonic()-started)/60:.1f} min.', flush=True)
    tests = pd.DataFrame(tests)
    finite = np.isfinite(tests.permutation_p)
    tests.loc[finite, 'q'] = false_discovery_control(tests.loc[finite, 'permutation_p'])
    scores = pd.DataFrame(records)
    tests = tests.merge(scores, on='unit_index', validate='many_to_one')
    tests['cv_gain'] = [r.cv_behavior_gain if r.factor == 'All behavior'
        else getattr(r, 'cv_unique_'+r.factor) for r in tests.itertuples()]
    tests['validated_association'] = (tests.q <= cfg.fdr) & (tests.cv_gain > 0) & (tests.cv_full_r2 > 0)
    metadata = units[['unit_index', 'global_unit_id', 'animal', 'recording_file', 'label', 'ccf_acronym', 'decoder_label']]
    variability = pd.read_csv(source/'shape_flexibility'/'ranked_neurons.csv')
    summary = metadata.merge(scores, on='unit_index', validate='one_to_one').merge(
        variability[['unit_index', 'excess_variability', 'variability_rank']], on='unit_index', validate='one_to_one')
    labels, associations, joint = [], [], []
    for unit in summary.itertuples():
        part = tests[tests.unit_index.eq(unit.unit_index)]
        positive = part[part.validated_association & part.factor.ne('All behavior')].sort_values('cv_gain', ascending=False)
        combined = part[part.factor.eq('All behavior')]
        joint_pass = bool(len(combined) and combined.validated_association.iloc[0])
        labels.append('Insufficient trials' if not np.isfinite(unit.cv_full_r2) else
            (positive.factor.iloc[0] if len(positive) else ('Shared behavior' if joint_pass else 'Unresolved')))
        associations.append('; '.join(positive.factor))
        joint.append(joint_pass)
    summary['dominant_association'] = labels
    summary['associations'] = associations
    summary['behavior_validated'] = joint
    summary.to_csv(output/'neuron_profiles.csv', index=False)
    tests.merge(metadata, on='unit_index', validate='many_to_one').to_csv(output/'factor_tests.csv', index=False)
    summary.groupby(['animal', 'dominant_association']).size().unstack(fill_value=0).to_csv(output/'animal_group_counts.csv')
    summary.groupby(['ccf_acronym', 'label', 'dominant_association']).size().rename('neurons').to_csv(output/'group_composition.csv')
    summary_rows = []
    for factor, group in tests.groupby('factor', sort=False):
        selected = group[group.validated_association]
        summary_rows.append(dict(factor=factor, tested=int(group.q.notna().sum()),
            fdr_associated=int((group.q <= cfg.fdr).sum()), validated=len(selected),
            median_cv_gain_all=group.cv_gain.median(), median_cv_gain_validated=selected.cv_gain.median()))
    factors = pd.DataFrame(summary_rows)
    factors.to_csv(output/'factor_summary.csv', index=False)
    cfg.resolved = dict(model_sha256=model_hash, source_fingerprint=saved.resolved.fingerprint,
        features=FEATURES, groups=GROUPS, window_s=[-.5, 5.], bin_size_s=.05,
        shape='Temporal mean removed and L2 normalized independently on each trial; undefined/zero-spike trials omitted',
        control='Per-neuron cubic session progression, log spike count, and chosen reward probability; conditional tests control all other behavioral factors',
        inference='Freedman-Lane residual permutation within 20 original-trial blocks; shared random keys across simultaneous units; BH across all neuron x factor tests including joint behavior',
        validation='Nested ridge: alpha chosen separately per model with 3 inner blocked folds; train-fold scaling, 5 outer folds x 3 repeats; hold out 5-original-trial blocks, purge adjacent trials in inner and outer folds; all scores normalized by training-mean prediction error',
        grouping='Requires full-model held-out R2 > 0, FDR support and positive held-out unique contribution; dominant label is largest positive unique gain; Shared behavior requires positive joint gain and joint FDR but no validated individual factor',
        interpretation='Exploratory contemporaneous associations, not causal or future-behavior predictions; functional profiles do not establish discrete cell classes; session progression is descriptive CV only',
        eligible_neurons=int(summary.cv_full_r2.notna().sum()), total_neurons=len(summary),
        eligible_neuron_trials=int(data.eligible.sum()), fdr_tests=int(finite.sum()),
        elapsed_seconds=time.monotonic()-started)
    OmegaConf.save(cfg, output/'config.yaml')
    from src.experiments.responses.dunl_shape_behavior_profiles_plot import draw
    draw(summary, tests, factors, data, shapes, times, output)
    print(factors.to_string(index=False), flush=True)
    print(summary.dominant_association.value_counts().to_string(), flush=True)
    print(summary.nsmallest(12, 'variability_rank')[['unit_index', 'variability_rank', 'dominant_association',
        'cv_full_r2', 'cv_time_gain', 'cv_behavior_gain']].to_string(index=False), flush=True)
