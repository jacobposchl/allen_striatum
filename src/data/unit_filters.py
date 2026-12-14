"""Shared, explicitly overridable unit eligibility for analyses."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve


def load_unit_filters(overrides=None):
    defaults = OmegaConf.load(resolve('src/configs/unit_filters.yaml'))
    if overrides is not None:
        unknown = set(overrides) - set(defaults)
        if unknown:
            raise ValueError(f'Unknown unit-filter settings: {sorted(unknown)}')
        defaults = OmegaConf.merge(defaults, overrides)
    if not defaults.sorting or any(x not in ('sua', 'mua', 'noise') for x in defaults.sorting):
        raise ValueError('sorting must contain recognized decoder labels')
    if defaults.regions is not None and (
            not OmegaConf.is_list(defaults.regions) or not defaults.regions
            or any(not isinstance(region, str) or not region.strip() for region in defaults.regions)):
        raise ValueError('regions must be a nonempty list of region names, or null for no anatomy filter')
    for name in ('require_default_qc', 'require_drift_ptp'):
        if not isinstance(defaults[name], bool):
            raise ValueError(f'{name} must be a boolean')
    if defaults.qc_field not in ('default_qc', 'default_qc_behavior'):
        raise ValueError('qc_field must be default_qc or default_qc_behavior')
    return defaults


def unit_filter_mask(units, filters=None):
    """Apply shared anatomy and quality criteria, requiring their source columns."""
    cfg = load_unit_filters(filters)
    required = ['decoder_label']
    if cfg.regions is not None:
        required.append('ccf_acronym')
    if cfg.require_default_qc:
        required.append(cfg.qc_field)
    if cfg.require_drift_ptp:
        required.append('drift_ptp')
    missing = set(required) - set(units)
    if missing:
        raise ValueError(f'Required unit-filter columns are unavailable: {sorted(missing)}')
    keep = units.decoder_label.astype('string').str.strip().str.lower().isin(cfg.sorting)
    if cfg.regions is not None:
        keep &= units.ccf_acronym.isin(cfg.regions)
    if cfg.require_default_qc:
        qc = units[cfg.qc_field].astype('string').str.strip().str.lower()
        keep &= qc.isin(['true', '1', '1.0'])
    if cfg.require_drift_ptp:
        # Availability only: no threshold on the magnitude of drift.
        keep &= pd.to_numeric(units.drift_ptp, errors='coerce').notna()
    return np.asarray(keep.fillna(False), dtype=bool)
