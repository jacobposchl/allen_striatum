"""Reconcile saved waveform tables against the behavior-QC and atlas rosters."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask


WAVE = ['trough_half_width_ms', 'trough_to_peak_ms', 'peak_trough_signed_ratio',
        'repolarization_uv_per_ms', 'recovery_uv_per_ms', 'amplitude_uv']
XYZ = ['ccf_ap', 'ccf_ml', 'ccf_dv']
STRATA = ['recording', 'region', 'decoder_label']
MICE = ['745502', '745505', '753618', '754313']
# D1 and D2 counts in each held-out animal, in MICE order.
ALL = [(35, 10), (60, 26), (4, 10), (3, 14)]
CP = [(33, 10), (46, 24), (1, 4), (1, 13)]
COMMON = [(35, 10), (12, 3), (4, 10), (3, 14)]
REGIONAL = 'cell_type_waveform_distributions'
POOLED = 'pooled_cell_type_distributions'
TABLE = 'unit_waveform_features.csv'
KEY = 'global_unit_id'
FILES = {
    'as-art-ws-wave': [f'{folder}/{file}' for folder in (REGIONAL, POOLED)
                       for file in (TABLE, 'config.yaml')],
    'as-art-ws-recover': ['behavior_quality_recovery/unit_behavior_quality.csv'],
    'as-art-ws-atlas': ['ccf_probe_views/unit_coordinates.csv'],
    'as-art-ws-counts': ['session_unit_counts/session_unit_counts.csv'],
}
# LF-normalized files inspected for the split feasibility check.
FROZEN = {
    f'{REGIONAL}/{TABLE}': '9dee97d95429d3b05ac98e2b8039b95665d5e04ae88ca3653fdb73fcd07c638d',
    f'{POOLED}/{TABLE}': 'd850c6d3f619c589f21ecec266c7fe508c621e5e7f4fab93af2d4556555bd6cd',
    'ccf_probe_views/unit_coordinates.csv': 'd72b1a2956bda18eb1796fada7b23f1aa00c50fe315ffcf250975196b6fd43e4',
    'session_unit_counts/session_unit_counts.csv': '868f52dcb6f7fe13553414a4ab753f82aca3232395d11431daa7ebc388474e14',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def counts(labels):
    """D1 is positive. All reported count pairs put D1 first."""
    n = int(np.sum(labels))
    return n, len(labels) - n


def versions(root):
    hashes, inputs = {}, []
    for collection, paths in FILES.items():
        for name in paths:
            file = root / name
            require(file.stat().st_size < 3_000_000, f'Unexpected input size: {name}')
            raw = file.read_bytes()
            hashes[name] = sha256(raw).hexdigest()
            if name in FROZEN:
                normalized = raw.replace(b'\r\n', b'\n')
                require(sha256(normalized).hexdigest() == FROZEN[name], f'Changed input: {name}')
        digest = sha256(''.join(hashes[k] for k in paths).encode()).hexdigest()
        inputs.append(dict(collectionId=collection, versionId=f'{collection}-{digest}'))
    return hashes, inputs


def load_cohort(root: Path):
    hashes, inputs = versions(root)
    filters = OmegaConf.to_container(load_unit_filters())
    config = OmegaConf.load(resolve('src/configs/cell_type_waveform_distributions.yaml'))
    configs = [OmegaConf.load(root / REGIONAL / 'config.yaml'),
               OmegaConf.load(root / POOLED / 'config.yaml').waveform]
    for cfg in configs:
        require(cfg.feature_sources == config.feature_sources and list(cfg.feature_sources) == WAVE,
                'Waveform units or aliases changed')
        require(list(cfg.labels) == ['D1', 'D2']
                and dict(regions=list(cfg.regions), **OmegaConf.to_container(cfg.unit_filters))
                == filters,
                'Unexpected saved filter policy')

    def read(name):
        return pd.read_csv(root / name, dtype={'animal': str}, float_precision='round_trip')

    quality = read(FILES['as-art-ws-recover'][0])
    atlas = read(FILES['as-art-ws-atlas'][0])
    sessions = read(FILES['as-art-ws-counts'][0])
    eligible = quality.loc[unit_filter_mask(quality)].set_index(KEY, verify_integrity=True)
    require(quality[KEY].is_unique and len(eligible) == 856, 'Behavior-QC roster changed')
    require(quality.behavior_eligible.eq(unit_filter_mask(quality, {'regions': None})).all()
            and set(quality.loc[quality.behavior_eligible, KEY]) == set(atlas[KEY]),
            'QC and atlas eligibility disagree')
    require(atlas[KEY].is_unique and not atlas.duplicated(['recording_file', 'id']).any(),
            'Ambiguous atlas keys')
    units = atlas.loc[unit_filter_mask(atlas)].set_index(KEY, verify_integrity=True)
    identity = atlas[KEY].str.split('/', expand=True)
    require(identity[0].eq(atlas.animal).all() and identity[1].str[:10].eq(atlas.session_date).all()
            and (identity[0] + '_' + identity[1] + '_' + identity[2]).eq(atlas.recording_file).all()
            and identity[3].astype(int).eq(atlas.id).all(), 'Incorrect composite keys')
    fields = ['recording_file', 'label', 'decoder_label', 'ccf_acronym',
              'default_qc_behavior', 'drift_ptp']
    pd.testing.assert_frame_equal(eligible[fields].sort_index(), units[fields].sort_index(),
                                  check_exact=True)
    units['session'] = units.index.str.split('/').str[1]
    observed = units.groupby(['animal', 'session', 'label']).size().unstack(fill_value=0)
    observed = observed.rename(columns={'Unlabeled': 'Untagged'})
    observed['total'] = observed.sum(axis=1)
    by_region = pd.crosstab(units.ccf_acronym, units.label).loc[
        ['CP', 'ACB'], ['D1', 'D2', 'Unlabeled']]
    np.testing.assert_array_equal(by_region.values, [[81, 51, 526], [21, 9, 168]])
    pd.testing.assert_frame_equal(observed.sort_index(), sessions.set_index(['animal', 'session'])
                                  .sort_index(), check_names=False, check_dtype=False)
    require(len(sessions) == units.recording_file.nunique() == 11, 'Recording map changed')
    tagged = units[units.label.isin(['D1', 'D2'])].rename(
        columns={'id': 'source_unit_row', 'recording_file': 'recording', 'ccf_acronym': 'region'})
    regional, pooled = [read(f'{name}/{TABLE}').set_index(KEY, verify_integrity=True)
                        .sort_index() for name in (REGIONAL, POOLED)]
    require(regional.group.eq(regional.region + '-' + regional.label).all()
            and pooled.group.eq(pooled.label).all(), 'Unexpected group label')
    pd.testing.assert_frame_equal(regional.drop(columns='group'), pooled.drop(columns='group'),
                                  check_exact=True)
    same = ['recording', 'source_unit_row', 'animal', 'session', 'label', 'region',
            'decoder_label', 'default_qc_behavior', 'drift_ptp']
    pd.testing.assert_frame_equal(regional[same], tagged[same].sort_index(), check_exact=True,
                                  check_dtype=False)
    data = regional.join(tagged[XYZ], validate='one_to_one').reset_index()
    require(len(data) == 162 and data.recording.nunique() == data.session.nunique() == 10
            and not data.duplicated(['recording', 'source_unit_row']).any()
            and data[KEY].str.rsplit('/', n=1).str[0].str.replace('/', '_', regex=False)
            .eq(data.recording).all(), 'Unexpected tagged unit identities')
    require(np.isfinite(data[WAVE + XYZ].to_numpy(float)).all(), 'Incomplete predictor matrix')
    require((data[[WAVE[k] for k in (0, 1, 3, 5)]] > 0).all().all()
            and data[WAVE[2]].lt(0).all(), 'Check waveform units and signs')
    alt = data.session.str[:10].isin(['2024-12-12', '2024-12-13'])
    for field in WAVE:
        sources = config.feature_sources[field]
        expected = np.where(alt, sources[-1].column, sources[0].column)
        require(data[field + '_source'].eq(expected).all(), f'Changed sources for {field}')
    data['alternate_source'] = alt
    data['d1'] = data.label.eq('D1').astype(int)
    require(counts(data.loc[alt, 'd1']) == (48, 23) and set(data.loc[alt, 'animal']) == {'745505'}
            and counts(data.loc[data.decoder_label == 'mua', 'd1']) == (93, 48),
            'Source or sorting composition changed')
    paired = data.groupby(STRATA).filter(lambda g: g.d1.nunique() == 2)
    require(paired.groupby(STRATA).ngroups == 13 and paired.recording.nunique() == 7
            and counts(paired.d1) == (93, 48), 'Change in matched strata')
    audit = dict(root=str(root), input_sha256=hashes, inputs=inputs, filters=filters,
                 feature_sources=OmegaConf.to_container(config.feature_sources),
                 eligible=len(units), untagged=len(units) - len(data),
                 by_region=by_region.to_dict('index'), records_with_tags=data.recording.nunique(),
                 records_with_both=int(data.groupby('recording').d1.nunique().eq(2).sum()),
                 source_counts=pd.crosstab(data.alternate_source.astype(str),
                                           data.label).to_dict('index'),
                 sorting_counts=pd.crosstab(data.decoder_label, data.label).to_dict('index'),
                 missing=data[WAVE + XYZ].isna().sum().to_dict())
    return data, audit
