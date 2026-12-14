"""Kernel contribution occupancy on frozen-model test trials."""
import hashlib

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from omegaconf import OmegaConf
from scipy.stats import false_discovery_control

from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.shared_temporal_data import collect_trials
from src.experiments.responses.shared_temporal_factors import time_masks
from src.experiments.responses.dunl_search_fit import prepare_data
from src.experiments.responses.dunl_kernel_occupancy_stats import matched_usage
from src.models.dunl_response import load_reference, make_model, predict


def kernel_contributions(model, code):
    """Separate additive log-rate components, cropped to the observed trial window."""
    contribution = F.conv_transpose1d(code, model.H, groups=model.kernel_num)
    pad = model.kernel_length-1
    return contribution[..., pad:-pad] if pad else contribution


def infer_usage(model, data, units, cfg, dt, masks=None):
    n_units, n_kernels = len(units), model.kernel_num
    count = np.bincount(data['unit'], minlength=n_units)
    rms = np.zeros((n_units, n_kernels))
    active = np.zeros_like(rms)
    halves = np.zeros((2, n_units, n_kernels))
    half_counts = np.zeros((2, n_units), dtype=int)
    firing = np.zeros(n_units)
    parity = np.concatenate([np.arange(len(rows)) % 2 for rows in data['rows']])
    maximum_error = 0.
    clipped = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(data['unit']), cfg.batch_size):
            end = min(start+cfg.batch_size, len(data['unit']))
            y = data['counts'][start:end]
            indices = data['unit'][start:end]
            background = data['background'][indices]
            observed, target = torch.ones_like(y), torch.ones_like(y)
            if masks is not None:
                phase = data['phase'][start:end] % len(masks)
                observed = torch.as_tensor(np.stack([masks[i][0] for i in phase])[:, None],
                                           device=y.device, dtype=y.dtype)
                target = torch.as_tensor(np.stack([masks[i][1] for i in phase])[:, None],
                                         device=y.device, dtype=y.dtype)
            log_rate, code = predict(model, y, observed, background)
            contributions = kernel_contributions(model, code)
            baseline, _ = predict(model, y, observed, background, background_only=True)
            difference = log_rate-(baseline+contributions.sum(dim=1, keepdim=True)).clamp(-12., 5.)
            maximum_error = max(maximum_error, float(difference.abs().max()))
            clipped += int(((log_rate <= -12+1e-6) | (log_rate >= 5-1e-6)).sum())
            amplitude = ((contributions.square()*target).sum(dim=-1)/target.sum(dim=-1)).sqrt().cpu().numpy()
            np.add.at(rms, indices, amplitude)
            np.add.at(active, indices, amplitude > cfg.activity_tolerance)
            np.add.at(firing, indices, y.mean(dim=(1, 2)).cpu().numpy()/dt)
            for half in range(2):
                keep = parity[start:end] == half
                np.add.at(halves[half], indices[keep], amplitude[keep])
                np.add.at(half_counts[half], indices[keep], 1)
    if maximum_error > 1e-4:
        raise ValueError(f'Kernel contributions do not reconstruct the fitted log rate: {maximum_error}')
    if not np.isfinite(rms).all() or np.any(count == 0):
        raise ValueError('Nonfinite usage or missing test trials')
    rms /= count[:, None]
    active /= count[:, None]
    total = rms.sum(axis=1)
    share = np.divide(rms, total[:, None], out=np.full_like(rms, np.nan), where=total[:, None] > 0)
    halves /= np.maximum(half_counts[..., None], 1)
    half_shares = np.divide(halves, halves.sum(axis=-1, keepdims=True),
                            out=np.full_like(halves, np.nan), where=halves.sum(axis=-1, keepdims=True) > 0)
    reliability = 1-.5*np.abs(half_shares[0]-half_shares[1]).sum(axis=1)
    fields = ['unit_index', 'global_unit_id', 'animal', 'recording_file', 'ccf_acronym', 'label',
              'decoder_label', 'ccf_ap', 'ccf_dv', 'ccf_ml']
    summary = units[fields].copy()
    summary['test_trials'] = count
    summary['mean_rate_hz'] = firing/count
    summary['total_contribution_rms'] = total
    summary['dominant_kernel'] = np.where(total > 0, np.nan_to_num(share).argmax(axis=1)+1, 0)
    summary['dominant_share'] = np.where(total > 0, np.nan_to_num(share).max(axis=1), np.nan)
    summary['effective_kernels'] = np.divide(1., np.nansum(share**2, axis=1),
        out=np.full(n_units, np.nan), where=total > 0)
    summary['split_half_overlap'] = reliability
    long = pd.DataFrame(dict(unit_index=np.repeat(np.arange(n_units), n_kernels),
        kernel=np.tile(np.arange(1, n_kernels+1), n_units), contribution_rms=rms.ravel(),
        usage_share=share.ravel(), active_trial_fraction=active.ravel()))
    audit = dict(test_neuron_trials=len(data['unit']), maximum_log_rate_sum_error=maximum_error,
                 clipped_bins=clipped, zero_usage_units=int(np.sum(total == 0)))
    return summary, long, share, audit


def run(cfg):
    require_compute()
    torch.set_num_threads(2)
    source, output = resolve(cfg.source), resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    saved_cfg = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(saved_cfg.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Fitted model uses different unit filters')
    source_cfg = saved_cfg.resolved.source_config
    sessions, units, _, edges = collect_trials(source_cfg)
    saved_units = pd.read_csv(source/'units.csv')
    np.testing.assert_array_equal(units.global_unit_id, saved_units.global_unit_id)
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('Model cohort no longer passes shared unit filters')
    split_table = pd.read_csv(source/'trial_splits.csv')
    for session in sessions:
        recording = session['units'].recording_file.iloc[0]
        split = split_table[split_table.recording_file == recording].set_index('source_trial_row')
        split = split.loc[session['trials'].source_trial_row]
        np.testing.assert_allclose(split.go_cue_s, session['trials'].goCue_start_time)
        session['split'] = split.split.to_numpy()
    fitted = torch.load(source/'model.pt', map_location='cpu', weights_only=False)
    np.testing.assert_array_equal(fitted['unit_ids'], units.global_unit_id)
    model_cfg = OmegaConf.merge(saved_cfg, {'unrolling_steps': fitted['spec']['steps']})
    reference = load_reference(resolve(saved_cfg.reference_root)/'model.py', saved_cfg.reference_sha256)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    spec = fitted['spec']
    model = make_model(reference, spec['kernels'], spec['length'], spec['sparsity'], model_cfg, device)
    model.load_state_dict(fitted['state_dict'])
    data = prepare_data(sessions, ['test'], fitted['background'], device)
    print(f'Inferring kernel contributions on {len(data["unit"]):,} test neuron-trials.', flush=True)
    modes = {'full': None, 'masked': time_masks(len(edges)-1, source_cfg)}
    units.groupby(['animal', 'recording_file', 'ccf_acronym', 'label']).size().rename('units').reset_index().to_csv(
        output/'group_counts.csv', index=False)
    contrasts, globals_, animals, strata = [], [], [], []
    audits = {}
    for mode, masks in modes.items():
        print(f'Computing {mode} contribution usage.', flush=True)
        summary, occupancy, shares, audit = infer_usage(model, data, units, cfg, source_cfg.bin_size_s, masks)
        audits[mode] = audit
        prefix = '' if mode == 'full' else 'masked_'
        summary.to_csv(output/(prefix+'neuron_summary.csv'), index=False)
        occupancy.to_csv(output/(prefix+'unit_kernel_usage.csv'), index=False)
        usable = np.isfinite(shares).all(axis=1)
        compared = summary.loc[usable].reset_index(drop=True)
        values = shares[usable]
        for field, positive, negative, adjustment in [
            ('ccf_acronym', 'CP', 'ACB', 'label'), ('label', 'D1', 'D2', 'ccf_acronym')]:
            for rate_match in [False, True]:
                print(f'{mode}: {positive} vs {negative}; rate matching={rate_match}.', flush=True)
                result = matched_usage(compared, values, field, positive, negative, adjustment, cfg, rate_match)
                contrasts.append(result[0].assign(mode=mode))
                globals_.append(dict(result[1], mode=mode))
                animals.append(result[2].assign(mode=mode)); strata.append(result[3].assign(mode=mode))
    contrasts = pd.concat(contrasts, ignore_index=True)
    contrasts['fdr_q'] = false_discovery_control(contrasts.permutation_p.to_numpy())
    globals_ = pd.DataFrame(globals_)
    order = np.argsort(globals_.permutation_p.to_numpy())
    globals_.loc[order, 'holm_p'] = np.minimum(1, np.maximum.accumulate(
        globals_.permutation_p.to_numpy()[order]*(len(order)-np.arange(len(order)))))
    contrasts.to_csv(output/'kernel_group_tests.csv', index=False)
    globals_.to_csv(output/'global_group_tests.csv', index=False)
    pd.concat(animals, ignore_index=True).to_csv(output/'animal_kernel_contrasts.csv', index=False)
    pd.concat(strata, ignore_index=True).to_csv(output/'comparison_strata.csv', index=False)
    cfg.resolved = dict(model_sha256=hashlib.sha256((source/'model.pt').read_bytes()).hexdigest(),
        source_fingerprint=saved_cfg.resolved.fingerprint, model=spec, units=len(units), audits=audits,
        window_s=list(source_cfg.window_s), bin_size_s=float(source_cfg.bin_size_s),
        inference='All bins observed on original interleaved test trials; frozen final model; no refitting',
        sensitivity='Repeat inference with the original guarded validation masks, measuring contribution RMS only at hidden target bins; added to check sharp-kernel dominance',
        usage='RMS of each additive log-rate kernel contribution within the trial window; averaged over test trials, then normalized across kernels per neuron',
        activation='Fraction of test trials with contribution RMS above numerical tolerance; descriptive only',
        split_half='One minus total-variation distance between usage shares from alternating test trials',
        matching='Region: within recording and cell label. Cell type: within recording and region. Sensitivity: additionally match within firing-rate tertiles',
        weighting='Overlap weights within recording; equal recording weights within animal; equal animal weights',
        global_test='Total-variation distance between matched group-average usage profiles; 9999 within-stratum neuron-label shuffles',
        multiplicity='Holm over 8 global tests; BH FDR over all 128 per-kernel tests across both inference modes and both matching controls',
        interpretation='Conditional associations in four sampled animals; usage shares are not spike fractions or cell-class assignments')
    OmegaConf.save(cfg, output/'config.yaml')
    print(globals_.to_string(index=False), flush=True)
    print('Significant kernel contrasts:', contrasts[contrasts.fdr_q < .05].to_string(index=False), flush=True)
    from src.experiments.responses.dunl_kernel_occupancy_plot import draw
    draw(output, source)
    draw(output, source, mode='masked')
