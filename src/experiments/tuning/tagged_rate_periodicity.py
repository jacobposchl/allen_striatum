"""Search for repeating rates against fitted AR(1) noise, including split halves."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.signal import lfilter, windows
from scipy.stats import false_discovery_control

from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters


def load_counts(cfg):
    root = resolve(cfg.source)
    source = OmegaConf.load(root / 'config.yaml')
    filters = load_unit_filters(cfg.unit_filters)
    if load_unit_filters(source.unit_filters) != filters:
        raise ValueError('Cached eligibility differs; regenerate the source analysis')
    if source.domain != 'behavior':
        raise ValueError('This analysis expects behavior-session spike counts')
    units = pd.read_csv(root / 'tagged_units.csv', float_precision='round_trip')
    audits = pd.read_csv(root / 'selection_audit.csv').set_index('recording')
    current_parts = []
    for path in sorted(resolve(source.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, current = selected_units(recording, regions=source.regions, unit_filters=filters)
            current = current.loc[current.label.isin(source.labels)].copy()
            if current.empty:
                continue
            if path.stem not in audits.index or recording.identity != audits.loc[path.stem, 'source_identity']:
                raise ValueError(f'Source recording changed: {path.name}')
            current['recording'] = path.stem
            current_parts.append(current)
    current = pd.concat(current_parts).set_index('global_unit_id')
    if not current.index.is_unique or units.global_unit_id.duplicated().any():
        raise ValueError('Duplicate unit identities')
    if set(current.index) != set(units.global_unit_id):
        raise ValueError('Cached cohort differs from current shared-filter cohort')
    current = current.loc[units.global_unit_id]
    for field in ('recording', 'label', 'source_unit_row', 'decoder_label', 'drift_ptp'):
        np.testing.assert_array_equal(current[field].to_numpy(), units[field].to_numpy())
    for field in ('id', 'ccf_dv', 'ccf_ml'):
        units[field] = current[field].to_numpy()
    factor = round(cfg.bin_seconds / (source.bin_ms / 1000))
    if factor < 1 or not np.isclose(factor * source.bin_ms / 1000, cfg.bin_seconds):
        raise ValueError('Analysis bins must be an integer multiple of source bins')
    counts_by_unit = {}
    with np.load(root / 'tagged_firing_rates.npz', allow_pickle=False) as arrays:
        for key, group in units.groupby('array_key', sort=True):
            counts = arrays[key + '_spike_counts']
            exposure = arrays[key + '_bin_exposure_s']
            edges = arrays[key + '_bin_edges_s']
            if counts.shape != (len(group), len(exposure)) or np.any(counts < 0):
                raise ValueError(f'Invalid counts in {key}')
            np.testing.assert_allclose(exposure, np.diff(edges), atol=1e-8)
            np.testing.assert_array_equal(np.sort(group.array_row), np.arange(len(group)))
            n = int(np.floor((edges[-1] - edges[0]) / cfg.bin_seconds))
            used = n * factor
            np.testing.assert_allclose(np.diff(edges)[:used], source.bin_ms / 1000, atol=1e-8)
            coarse = counts[:, :used].reshape(len(group), n, factor).sum(axis=-1)
            np.testing.assert_array_equal(coarse.sum(axis=1), counts[:, :used].sum(axis=1))
            for unit in group.itertuples():
                counts_by_unit[unit.global_unit_id] = coarse[unit.array_row]
    return units, counts_by_unit, filters, source


def spectral_design(n, cfg, minimum_cycles):
    time = np.linspace(-1, 1, n)
    polynomial = np.polynomial.legendre.legvander(time, int(cfg.detrend_degree))
    basis = np.linalg.qr(polynomial)[0]
    nfft = n * int(cfg.frequency_oversampling)
    frequencies = np.fft.rfftfreq(nfft, float(cfg.bin_seconds))
    keep = ((frequencies >= minimum_cycles / (n * cfg.bin_seconds) - 1e-12)
            & (frequencies <= 1 / (60 * cfg.minimum_period_minutes) + 1e-12))
    if not keep.any():
        raise ValueError('Recording is too short for the requested period range')
    return dict(basis=basis, nfft=nfft, keep=keep, frequencies=frequencies[keep],
                window=windows.hann(n, sym=False),
                cosine=np.cos(2 * np.pi * frequencies[keep] * cfg.bin_seconds))


def spectral_scores(values, design):
    """Refit the trend and AR background for each observed or surrogate series."""
    values = np.atleast_2d(values)
    basis = design['basis']
    residual = values - (values @ basis) @ basis.T
    previous, following = residual[:, :-1], residual[:, 1:]
    denominator = np.sum(previous ** 2, axis=1)
    phi = np.clip(np.sum(previous * following, axis=1) / np.maximum(denominator, 1e-20), 0, .98)
    innovations = following - phi[:, None] * previous
    innovations -= innovations.mean(axis=1, keepdims=True)
    variance = np.maximum(np.mean(innovations ** 2, axis=1), 1e-20)
    power = np.abs(np.fft.rfft(residual * design['window'], n=design['nfft'], axis=1)) ** 2
    power = power[:, design['keep']] / np.sum(design['window'] ** 2)
    background = variance[:, None] / (1 + phi[:, None] ** 2 - 2 * phi[:, None] * design['cosine'])
    return power / background, residual, phi, innovations


def test_series(values, cfg, rng, minimum_cycles=None):
    """Bootstrap the maximum spectral excess over all searched frequencies."""
    if minimum_cycles is None:
        minimum_cycles = cfg.minimum_cycles
    design = spectral_design(len(values), cfg, minimum_cycles)
    ratios, residual, phi, innovations = spectral_scores(values, design)
    ratios, residual, phi, innovations = ratios[0], residual[0], float(phi[0]), innovations[0]
    peak = int(np.argmax(ratios))
    score = float(ratios[peak])
    maxima = np.empty(int(cfg.surrogates))
    burn = max(50, int(np.ceil(np.log(1e-8) / np.log(max(phi, .01)))))
    for start in range(0, len(maxima), int(cfg.surrogate_batch)):
        stop = min(start + int(cfg.surrogate_batch), len(maxima))
        noise = rng.choice(innovations, size=(stop - start, len(values) + burn))
        simulated = lfilter([1], [1, -phi], noise, axis=1)[:, burn:]
        null_ratios = spectral_scores(simulated, design)[0]
        maxima[start:stop] = null_ratios.max(axis=1)
    p = (1 + np.count_nonzero(maxima >= score)) / (1 + len(maxima))
    if np.std(residual) < 1e-10:
        p = 1.
    return dict(period_minutes=1 / design['frequencies'][peak] / 60,
                score=score, p=p, phi=phi, residual=residual,
                periods=1 / design['frequencies'] / 60, ratios=ratios,
                threshold95=float(np.quantile(maxima, .95)))


def harmonic_fit(rates, period_minutes, cfg):
    time = (np.arange(len(rates)) + .5) * cfg.bin_seconds / 60
    baseline = np.polynomial.legendre.legvander(np.linspace(-1, 1, len(rates)), int(cfg.detrend_degree))
    angle = 2 * np.pi * time / period_minutes
    design = np.column_stack((baseline, np.sin(angle), np.cos(angle)))
    coefficients = np.linalg.lstsq(design, rates, rcond=None)[0]
    fit = design @ coefficients
    trend = baseline @ np.linalg.lstsq(baseline, rates, rcond=None)[0]
    total = np.sum((rates - trend) ** 2)
    fraction = max(0., 1 - np.sum((rates - fit) ** 2) / total) if total > 1e-20 else 0.
    return fit, fraction, float(np.hypot(*coefficients[-2:]))


def run(cfg):
    require_compute()
    if cfg.transform != 'log1p_rate_hz' or cfg.minimum_cycles < 4:
        raise ValueError('Use log1p rates and at least four cycles for split-half checks')
    if cfg.bin_seconds <= 0 or cfg.minimum_period_minutes * 60 < 4 * cfg.bin_seconds:
        raise ValueError('The shortest period needs at least four bins')
    units, counts, filters, source = load_counts(cfg)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    rows, details = [], {}
    # A fixed unit order makes the seed independent of the original display order.
    units = units.sort_values('global_unit_id').reset_index(drop=True)
    seeds = np.random.SeedSequence(int(cfg.seed)).spawn(len(units))
    for index, unit in enumerate(units.itertuples()):
        rates = counts[unit.global_unit_id] / float(cfg.bin_seconds)
        transformed = np.log1p(rates)
        split = len(rates) // 2
        generators = [np.random.default_rng(seed) for seed in seeds[index].spawn(3)]
        full = test_series(transformed, cfg, generators[0])
        first = test_series(transformed[:split], cfg, generators[1], cfg.minimum_cycles / 2)
        second = test_series(transformed[split:], cfg, generators[2], cfg.minimum_cycles / 2)
        fit, fraction, amplitude = harmonic_fit(rates, full['period_minutes'], cfg)
        periods = [part['period_minutes'] for part in (full, first, second)]
        row = unit._asdict()
        row.pop('Index')
        row.update(duration_minutes=len(rates) * cfg.bin_seconds / 60,
                   analyzed_bins=len(rates), peak_period_minutes=full['period_minutes'],
                   cycles=len(rates) * cfg.bin_seconds / 60 / full['period_minutes'],
                   peak_score=full['score'], ar1_phi=full['phi'], p_full=full['p'],
                   first_half_period_minutes=first['period_minutes'],
                   second_half_period_minutes=second['period_minutes'],
                   p_first_half=first['p'], p_second_half=second['p'],
                   p_repeated=max(full['p'], first['p'], second['p']),
                   period_ratio=max(periods) / min(periods),
                   detrended_variance_fraction=fraction, sinusoid_amplitude_hz=amplitude)
        rows.append(row)
        details[unit.global_unit_id] = dict(rates=rates, full=full, first=first, second=second, fit=fit)
        if (index + 1) % 20 == 0 or index + 1 == len(units):
            print(f'Tested {index + 1}/{len(units)} units, full recording and both halves', flush=True)
    table = pd.DataFrame(rows)
    table['q_full'] = false_discovery_control(table.p_full, method='bh')
    table['q_repeated'] = false_discovery_control(table.p_repeated, method='bh')
    table['q_full_by'] = false_discovery_control(table.p_full, method='by')
    table['q_repeated_by'] = false_discovery_control(table.p_repeated, method='by')
    sensitivity_cfg = OmegaConf.merge(cfg, cfg.sensitivity)
    _, sensitivity_counts, _, _ = load_counts(sensitivity_cfg)
    sensitivity_seeds = np.random.SeedSequence(int(cfg.seed) + 1).spawn(len(units))
    sensitivity = []
    for index, unit in enumerate(units.itertuples()):
        rates = sensitivity_counts[unit.global_unit_id] / float(sensitivity_cfg.bin_seconds)
        result = test_series(np.log1p(rates), sensitivity_cfg,
                             np.random.default_rng(sensitivity_seeds[index]))
        half_seeds = sensitivity_seeds[index].spawn(2)
        split = len(rates)//2
        halves = [test_series(np.log1p(part), sensitivity_cfg,
                   np.random.default_rng(seed), cfg.minimum_cycles/2)
                  for part, seed in zip((rates[:split], rates[split:]), half_seeds)]
        periods = [part['period_minutes'] for part in [result, *halves]]
        sensitivity.append((result['period_minutes'], result['p'],
            halves[0]['period_minutes'], halves[1]['period_minutes'], halves[0]['p'], halves[1]['p'],
            max(part['p'] for part in [result, *halves]), max(periods)/min(periods)))
    table[['sensitivity_period_minutes', 'sensitivity_p',
           'sensitivity_first_half_period_minutes', 'sensitivity_second_half_period_minutes',
           'sensitivity_first_half_p', 'sensitivity_second_half_p',
           'sensitivity_repeated_p', 'sensitivity_period_ratio']] = sensitivity
    table['sensitivity_q'] = false_discovery_control(table.sensitivity_p, method='bh')
    table['sensitivity_repeated_q'] = false_discovery_control(table.sensitivity_repeated_p, method='bh')
    table['sensitivity_repeated_pass'] = ((table.sensitivity_repeated_q <= cfg.fdr)
                                         & (table.sensitivity_period_ratio <= cfg.period_agreement_ratio))
    # Account for the extra opportunity if either analysis is used to nominate units.
    either_p = np.minimum(1., 2 * np.minimum(table.p_full, table.sensitivity_p))
    table['q_either_bin_size'] = false_discovery_control(either_p, method='bh')
    table['full_pass'] = table.q_full <= cfg.fdr
    table['periods_agree'] = table.period_ratio <= cfg.period_agreement_ratio
    table['repeated_pass'] = (table.q_repeated <= cfg.fdr) & table.periods_agree
    table['status'] = np.select([table.repeated_pass, table.full_pass],
                                ['Repeated in both halves', 'Full recording only'], default='Not supported')
    table = table.sort_values(['repeated_pass', 'full_pass', 'q_full', 'p_full', 'peak_score'],
                              ascending=[False, False, True, True, False])
    table.to_csv(output / 'unit_periodicity.csv', index=False)
    tables = []
    for unit_id, detail in details.items():
        rates = detail['rates']
        tables.append(pd.DataFrame(dict(global_unit_id=unit_id,
            time_minutes=(np.arange(len(rates)) + .5) * cfg.bin_seconds / 60,
            rate_hz=rates, detrended_log1p_rate=detail['full']['residual'])))
    pd.concat(tables, ignore_index=True).to_csv(output / 'binned_rates.csv', index=False)
    summary = table.groupby(['label', 'status']).size().rename('units').reset_index()
    summary.to_csv(output / 'summary.csv', index=False)
    saved = OmegaConf.merge(cfg, {'unit_filters': filters, 'source_analysis': source,
        'unit_count': len(table), 'source_identity_and_current_cohort_verified': True,
        'null_model': 'AR(1), empirical centered innovations resampled, trend and AR refit per surrogate',
        'statistic': 'Maximum Hann-tapered spectral power / fitted AR(1) background across searched periods',
        'repeat_test': 'Maximum of full and two half-recording scan p-values; BH across all units; all three periods within configured ratio',
        'incomplete_end_bin': 'Discarded, less than bin_seconds per recording',
        'interpretation': 'Exploratory test of stable minute-scale repetition; not evidence for an intrinsic neuronal oscillator',
        'references': ['https://arxiv.org/abs/astro-ph/0412697',
                       'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html']})
    OmegaConf.save(saved, output / 'config.yaml')
    from src.experiments.tuning.tagged_rate_periodicity_plots import draw
    draw(table, details, cfg, output)
    print(summary.to_string(index=False), flush=True)
    print(f'Shorter-bin sensitivity: {(table.sensitivity_q <= cfg.fdr).sum()} / {len(table)} pass FDR', flush=True)
    print(f'Shorter-bin split-half replication: {table.sensitivity_repeated_pass.sum()} / {len(table)}', flush=True)
    print(f'Saved {output}', flush=True)
