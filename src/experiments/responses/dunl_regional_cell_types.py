"""Region-specific, firing-rate-matched D1/D2 comparisons of the frozen kernel fit."""
import hashlib

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import false_discovery_control

from src.data.io import resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.dunl_kernel_occupancy_stats import matched_usage
from src.experiments.responses.dunl_kernel_occupancy_plot import CELL_COLORS
from src.experiments.responses.dunl_kernel_group_tests_plot import draw


def run(source):
    cfg = OmegaConf.load(source/'config.yaml')
    if OmegaConf.to_container(cfg.unit_filters) != load_unit_filters():
        raise ValueError('Parent tests differ from current shared filters')
    model_source = resolve(cfg.source)
    if hashlib.sha256((model_source/'model.pt').read_bytes()).hexdigest() != cfg.resolved.model_sha256:
        raise ValueError('Model differs from the parent statistical analysis')
    units = pd.read_csv(model_source/'neuron_summary.csv')
    full = pd.read_csv(model_source/'units.csv')
    np.testing.assert_array_equal(units.global_unit_id, full.global_unit_id)
    if not unit_filter_mask(full, cfg.unit_filters).all():
        raise ValueError('Units no longer pass shared eligibility')
    usage = pd.read_csv(model_source/'unit_kernel_usage.csv').pivot(
        index='unit_index', columns='kernel', values='usage_share')
    output = model_source/'regional_cell_type_comparisons'
    output.mkdir(parents=True, exist_ok=True)
    tests, globals_, animals, strata, comparisons = [], [], [], [], []
    for region in ['CP', 'ACB']:
        selected = units[units.ccf_acronym == region].reset_index(drop=True)
        values = usage.loc[selected.unit_index].to_numpy()
        result = matched_usage(selected, values, 'label', 'D1', 'D2', 'ccf_acronym', cfg, rate_match=True)
        comparison = f'{region} D1 minus D2'
        for table in [result[0], result[2], result[3]]:
            table['comparison'] = comparison
            table['region'] = region
        result[1].update(comparison=comparison, region=region)
        tests.append(result[0]); globals_.append(result[1]); animals.append(result[2]); strata.append(result[3])
        comparisons.append((comparison, 'rate matched', ['D1', 'D2'], CELL_COLORS,
            f'{region} · D1 versus D2', f'{region.lower()}_d1_vs_d2.png'))
    table = pd.concat(tests, ignore_index=True)
    table['fdr_q'] = false_discovery_control(table.permutation_p.to_numpy())
    global_table = pd.DataFrame(globals_)
    order = np.argsort(global_table.permutation_p.to_numpy())
    global_table.loc[order, 'holm_p'] = np.minimum(1, np.maximum.accumulate(
        global_table.permutation_p.to_numpy()[order]*(len(order)-np.arange(len(order)))))
    table.to_csv(output/'kernel_tests.csv', index=False)
    global_table.to_csv(output/'global_tests.csv', index=False)
    pd.concat(animals, ignore_index=True).to_csv(output/'animal_effects.csv', index=False)
    pd.concat(strata, ignore_index=True).to_csv(output/'neuron_matching_audit.csv', index=False)
    units[units.label.isin(['D1', 'D2'])].groupby(['animal', 'recording_file', 'ccf_acronym', 'label']).size().rename(
        'units').reset_index().to_csv(output/'tagged_unit_counts.csv', index=False)
    saved = OmegaConf.create(dict(source=str(model_source), parent_tests=str(source), output=str(output),
        unit_filters=OmegaConf.to_container(cfg.unit_filters), permutations=cfg.permutations,
        rate_bins=cfg.rate_bins, seed=cfg.seed, resolved=dict(model_sha256=cfg.resolved.model_sha256,
        source_fingerprint=cfg.resolved.source_fingerprint,
        matching='Within each region: recording and firing-rate tertiles; only strata containing both D1 and D2',
        weighting='Overlap weights across strata within recording; equal recordings within animal; equal animals',
        multiplicity='Exploratory regional follow-up: BH across all 16 kernel tests; Holm across two global tests',
        interpretation='Conditional associations among matched sampled neurons; sparse ACB tagging limits support')))
    OmegaConf.save(saved, output/'config.yaml')
    draw(output, comparisons)
    print(global_table.to_string(index=False), flush=True)
    print(table[['region', 'kernel', 'difference_pp', 'permutation_p', 'fdr_q']].to_string(index=False), flush=True)
