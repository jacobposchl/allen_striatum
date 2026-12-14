"""Temporal recurrence of full neuron-by-trial joint representations."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from sklearn.preprocessing import SplineTransformer

from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction


def rolling_similarity(similarity, valid, window, minimum):
    """Mean cosine in complete windows, retaining missing trials on the time axis."""
    sums = np.cumsum(np.where(valid, similarity, 0), axis=-1, dtype=np.float64)
    counts = np.cumsum(valid, axis=-1, dtype=np.int32)
    sums = np.concatenate((np.zeros_like(sums[..., :1]), sums), axis=-1)
    counts = np.concatenate((np.zeros_like(counts[..., :1]), counts), axis=-1)
    sums = sums[..., window:] - sums[..., :-window]
    counts = counts[..., window:] - counts[..., :-window]
    return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts >= minimum)


def scan_recurrence(similarity, valid_a, valid_b, cfg, all_offsets=False):
    """Positive lag compares A(t) with B(t+lag); shifts never join across a seam."""
    batch, length, _ = similarity.shape
    offsets = np.arange(length) if all_offsets else np.arange(-cfg.maximum_lag, cfg.maximum_lag+1)
    time = np.arange(length)
    target = (time[None] + offsets[:, None]) % length
    values = similarity[:, time[None], target]
    valid = valid_a[:, None, :] & valid_b[:, target]
    rolling = rolling_similarity(values, valid, cfg.window_trials, cfg.minimum_valid_trials)
    starts = np.arange(rolling.shape[-1])
    # A and B must each be an unbroken, forward window in the original recording.
    permitted = (starts[None] + offsets[:, None]) % length <= length-cfg.window_trials
    if not all_offsets:
        permitted &= (starts[None]+offsets[:, None] >= 0)
        permitted &= (starts[None]+offsets[:, None]+cfg.window_trials <= length)
    rolling = np.where(permitted[None], rolling, np.nan)
    maxima = np.max(np.where(np.isfinite(rolling), rolling, -np.inf), axis=-1)
    locations = np.argmax(np.where(np.isfinite(rolling), rolling, -np.inf), axis=-1)
    return maxima.astype(np.float32), locations


def adjust_fdr(p):
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)
    return result


@torch.inference_mode()
def extract_session(cfg):
    source = Path(cfg.source)
    saved = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    training = OmegaConf.create(saved['config'])
    model = FrozenIdentityReconstruction(training.backbone, **OmegaConf.to_container(training.model)).eval()
    model.load_state_dict(saved['model'], strict=True)
    units = pd.read_csv(source/'recordings'/cfg.session/'units.csv')
    trials = pd.read_csv(source/'recordings'/cfg.session/'trials.csv')
    with np.load(source/'epochs'/f'epoch_{saved["epoch"]:02d}'/f'{cfg.session}_embeddings.npz') as arrays:
        identities = torch.from_numpy(arrays['static_embeddings'])
        states = torch.from_numpy(arrays['trial_latents'])
    if len(identities) != len(units) or len(states) != len(trials):
        raise ValueError('Saved latent order does not match session metadata')
    indices = trials.stored_trial_index.to_numpy(dtype=int)
    if np.any(np.diff(indices) <= 0) or np.any(np.diff(trials.onset_s) <= 0):
        raise ValueError('Trial indices and bout times must increase together')
    timeline = np.arange(indices.min(), indices.max()+1)
    position = indices-timeline[0]
    joint = np.empty((len(units), len(trials), model.decoder[-1].in_features), np.float32)
    decoded = np.empty((len(units), len(trials), model.decoder[-1].out_features), np.float32)
    for neuron in range(len(units)):
        identity = identities[neuron].expand(len(states), -1)
        hidden = model.decoder[:-1](torch.cat((identity, states), dim=-1))
        predicted = model.decoder[-1](hidden)
        torch.testing.assert_close(predicted, model.decode(identity, states), rtol=0, atol=0)
        joint[neuron], decoded[neuron] = hidden.numpy(), predicted.numpy()
    with np.load(source/'cache'/f'{cfg.session}.npz') as arrays:
        counts = arrays['counts'].transpose(1, 0, 2).astype(np.float32)
        factor = round(training.data.response_bin_s/training.data.bin_size_s)
        raw = counts.reshape(len(units), len(trials), -1, factor).sum(-1)/training.data.response_bin_s
        decoded = decoded*arrays['scale_hz'][:, None, None]+arrays['baseline_hz'].T[..., None]
        rates = raw.mean(-1)
        valid = counts.sum(-1) >= cfg.minimum_spikes
    centered = joint-joint.mean(1, keepdims=True)
    spline = SplineTransformer(n_knots=cfg.rate_spline_knots, degree=3, include_bias=False)
    design = spline.fit_transform(np.log1p(rates).reshape(-1, 1)).reshape(*rates.shape, -1)
    design -= design.mean(1, keepdims=True)
    coefficients = np.linalg.lstsq(design.reshape(-1, design.shape[-1]), centered.reshape(-1, joint.shape[-1]), rcond=None)[0]
    rate_residual = centered-design @ coefficients
    controlled = rate_residual-rate_residual.mean(0, keepdims=True)
    stages, variance = {}, []
    for name, values in [('Original', joint), ('Neuron centered', centered), ('Rate + population controlled', controlled)]:
        full = np.zeros((len(units), len(timeline), joint.shape[-1]), np.float32)
        norm = np.linalg.norm(values, axis=-1, keepdims=True)
        normalized = np.divide(values, norm, out=np.zeros_like(values), where=norm > 1e-8)
        full[:, position] = normalized
        stages[name] = full
        variance.append(dict(stage=name, squared_norm=float(np.square(values).sum()),
                             fraction_of_neuron_centered_energy=float(np.square(values).sum()/np.square(centered).sum())))
    mask = np.zeros((len(units), len(timeline)), bool)
    mask[:, position] = valid
    for value in stages.values():
        value[~mask] = 0
    responses = {}
    for name, value in [('observed', raw), ('reconstructed', decoded)]:
        full = np.full((len(units), len(timeline), raw.shape[-1]), np.nan, np.float32)
        full[:, position] = gaussian_filter1d(value, 1, axis=-1)
        responses[name] = full
    times = training.data.response_start_s+(np.arange(raw.shape[-1])+.5)*training.data.response_bin_s
    trial_table = pd.DataFrame({'stored_trial_index': timeline}).merge(trials, on='stored_trial_index', how='left', validate='one_to_one')
    return units, trial_table, stages, mask, responses, times, pd.DataFrame(variance)


def scan_pairs(stages, mask, cfg, output):
    pairs = np.column_stack(np.triu_indices(len(mask), 1))
    lags = np.arange(-cfg.maximum_lag, cfg.maximum_lag+1)
    length = mask.shape[1]
    shifts = np.arange(cfg.window_trials+cfg.maximum_lag, length-cfg.window_trials-cfg.maximum_lag+1)
    if not len(shifts):
        raise ValueError('Session is too short for separated shift controls')
    rows, cache = [], {}
    for stage, values in stages.items():
        peaks = np.empty((len(pairs), len(lags)), np.float32)
        starts = np.empty_like(peaks, dtype=int)
        shifted = np.empty((len(pairs), len(shifts)), np.float32) if stage == 'Rate + population controlled' else None
        tensor = torch.from_numpy(values)
        for start in range(0, len(pairs), cfg.pair_batch_size):
            selection = pairs[start:start+cfg.pair_batch_size]
            a, b = selection.T
            similarity = torch.bmm(tensor[a], tensor[b].transpose(1, 2)).numpy()
            peak, location = scan_recurrence(similarity, mask[a], mask[b], cfg)
            peaks[start:start+len(a)], starts[start:start+len(a)] = peak, location
            if shifted is not None:
                null_peak, _ = scan_recurrence(similarity, mask[a], mask[b], cfg, all_offsets=True)
                shifted[start:start+len(a)] = null_peak[:, (shifts[:, None]+lags[None]) % length].max(-1)
            if start % (cfg.pair_batch_size*100) == 0:
                print(f'{stage}: {start:,}/{len(pairs):,} neuron pairs', flush=True)
        chosen = np.argmax(peaks, axis=1)
        frame = pd.DataFrame(dict(stage=stage, neuron_a=pairs[:, 0], neuron_b=pairs[:, 1],
            peak_similarity=peaks[np.arange(len(pairs)), chosen], lag=lags[chosen],
            start=starts[np.arange(len(pairs)), chosen], zero_lag_peak=peaks[:, cfg.maximum_lag],
            zero_lag_start=starts[:, cfg.maximum_lag]))
        if shifted is not None:
            finite = np.isfinite(shifted)
            frame['shift_median'] = np.nanmedian(np.where(finite, shifted, np.nan), axis=1)
            frame['shift_95'] = np.nanquantile(np.where(finite, shifted, np.nan), .95, axis=1)
            p = (1+((shifted >= frame.peak_similarity.to_numpy()[:, None]) & finite).sum(1))/(1+finite.sum(1))
            frame['shift_p'] = p
            frame['shift_q'] = adjust_fdr(p)
            frame['excess_over_shift_95'] = frame.peak_similarity-frame.shift_95
            np.savez_compressed(output/'cache/shift_controls.npz', pairs=pairs, shifts=shifts, peaks=shifted)
        rows.append(frame)
        cache[stage] = dict(peaks=peaks, starts=starts)
        print(f'{stage}: median best window cosine {np.median(frame.peak_similarity):.3f}', flush=True)
    return pd.concat(rows, ignore_index=True), pairs, cache


def window_matrix(values, mask, start, cfg):
    segment = values[:, start:start+cfg.window_trials]
    valid = mask[:, start:start+cfg.window_trials].astype(float)
    numerator = segment.reshape(len(values), -1) @ segment.reshape(len(values), -1).T
    counts = valid @ valid.T
    return np.divide(numerator, counts, out=np.full_like(numerator, np.nan), where=counts >= cfg.minimum_valid_trials)


def choose_examples(metrics, cfg):
    controlled = metrics[metrics.stage.eq('Rate + population controlled')].copy()
    examples = []
    # These are explicitly exploratory selections, not held-out confirmations.
    candidates = controlled[controlled.zero_lag_peak >= cfg.minimum_example_peak]
    if candidates.empty:
        candidates = controlled
    zero = candidates.sort_values('zero_lag_window_gain', ascending=False).iloc[0].copy()
    zero['example'] = 'Transient same-trial pair'
    zero['lag'], zero['start'] = 0, int(zero.zero_lag_start)
    examples.append(zero)
    lagged = controlled[controlled.lag.ne(0)].sort_values('excess_over_shift_95', ascending=False)
    used = {(int(zero.neuron_a), int(zero.neuron_b))}
    for _, row in lagged.iterrows():
        pair = (int(row.neuron_a), int(row.neuron_b))
        if pair in used:
            continue
        row = row.copy()
        row['example'] = f'Lagged candidate {len(examples)}'
        examples.append(row); used.add(pair)
        if len(examples) == cfg.example_pairs:
            break
    return pd.DataFrame(examples).reset_index(drop=True)


def temporal_specificity(metrics, controlled, mask, cfg):
    """Separate a locally strong match from a pair that is similar all session."""
    rows = metrics.index[metrics.stage.eq('Rate + population controlled')]
    for start in range(0, len(rows), cfg.pair_batch_size):
        selected = rows[start:start+cfg.pair_batch_size]
        frame = metrics.loc[selected]
        a, b = frame.neuron_a.to_numpy(), frame.neuron_b.to_numpy()
        values = (controlled[a]*controlled[b]).sum(-1)
        valid = mask[a] & mask[b]
        time = np.arange(mask.shape[1])[None]
        begins = frame.zero_lag_start.to_numpy()[:, None]
        outside = valid & ((time < begins) | (time >= begins+cfg.window_trials))
        average = np.divide(np.where(outside, values, 0).sum(1), outside.sum(1),
                            out=np.full(len(frame), np.nan), where=outside.sum(1) > 0)
        metrics.loc[selected, 'zero_lag_outside_mean'] = average
        metrics.loc[selected, 'zero_lag_window_gain'] = frame.zero_lag_peak.to_numpy()-average
    return metrics


def run(cfg):
    output = Path(cfg.output)
    if not 1 <= cfg.minimum_valid_trials <= cfg.window_trials:
        raise ValueError('Invalid window coverage requirement')
    output.mkdir(parents=True, exist_ok=False)
    (output/'cache').mkdir()
    OmegaConf.save(cfg, output/'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    units, trials, stages, mask, responses, times, variance = extract_session(cfg)
    print(f'{cfg.session}: {len(units)} neurons, {trials.onset_s.notna().sum()} usable trials, '
          f'{len(trials)} original trial slots; {mask.sum():,} eligible neuron-trials', flush=True)
    units.to_csv(output/'units.csv', index=False)
    trials.to_csv(output/'trials.csv', index=False)
    variance.to_csv(output/'variance_control.csv', index=False)
    np.savez_compressed(output/'cache/session_sequences.npz', **stages, valid=mask,
                        **responses, response_times=times)
    metrics, pairs, cache = scan_pairs(stages, mask, cfg, output)
    metrics = temporal_specificity(metrics, stages['Rate + population controlled'], mask, cfg)
    metrics['unit_a'] = units.id.to_numpy()[metrics.neuron_a]
    metrics['unit_b'] = units.id.to_numpy()[metrics.neuron_b]
    metrics['start_stored_trial'] = trials.stored_trial_index.to_numpy()[metrics.start]
    metrics.to_csv(output/'pair_scan_metrics.csv', index=False)
    examples = choose_examples(metrics, cfg)
    from src.experiments.reconstruction.temporal_joint_similarity_plots import make_plots
    make_plots(units, trials, stages, mask, responses, times, metrics, examples, cfg, output)
    examples.to_csv(output/'example_pairs.csv', index=False)
    controlled = metrics[metrics.stage.eq('Rate + population controlled')]
    summary = pd.DataFrame([dict(session=cfg.session, neurons=len(units), usable_trials=int(trials.onset_s.notna().sum()),
        original_trial_slots=len(trials), neuron_pairs=len(pairs), eligible_neuron_trials=int(mask.sum()),
        median_peak_cosine=float(controlled.peak_similarity.median()),
        median_zero_lag_peak=float(controlled.zero_lag_peak.median()),
        best_lag_nonzero_fraction=float(controlled.lag.ne(0).mean()),
        pairs_above_shift_95=int(controlled.excess_over_shift_95.gt(0).sum()),
        pairs_shift_q_below_005=int(controlled.shift_q.lt(.05).sum()))])
    summary.to_csv(output/'summary.csv', index=False)
    (output/'methods.txt').write_text(
        'Full joint latents extracted from saved epoch-50 neuron identities and fixed-mask trial latents; no retraining.\n'
        'Session chosen for largest neuron × usable-trial count. All neurons, all usable trials; missing trials remain gaps.\n'
        f'Neuron-trial eligibility: at least {cfg.minimum_spikes} spikes. No renumbering after filtering.\n'
        'Original: L2-normalized original 256D joint vectors. Neuron centered: subtract each neuron mean.\n'
        'Controlled: neuron-center, regress shared cubic spline of log1p(window FR) with neuron-centered design, '
        'then subtract the population-mean residual vector on each trial. Finally L2 normalize.\n'
        'Descriptive nuisance fits use all usable neuron-trials, including low-count points; comparisons mask low counts. '
        'Population subtraction can remove biology and induce dependencies; it does not remove every nonlinear shared-input effect.\n'
        f'Scan all unique neuron pairs, {cfg.window_trials}-original-trial windows, minimum {cfg.minimum_valid_trials} '
        f'jointly eligible trials, lags {-cfg.maximum_lag} through {cfg.maximum_lag}. Positive lag: B follows A.\n'
        'Circular offset controls preserve each sequence and its missing-data mask; no evaluated window crosses the circular seam. '
        'Exclude near-zero shift centers within window+maximum lag; for each remaining center repeat the maximum search '
        'over every window and the same lag neighborhood. Empirical shift p-values include +1; BH across every neuron pair.\n'
        'Shift controls assume approximate temporal stationarity; drift and behavior changes limit that assumption. '
        'These are exploratory surrogate comparisons, not proof of connectivity or independent coordinated firing.\n'
        'Same-trial example selected for largest window-versus-rest gain among pairs with peak cosine at least 0.5; '
        'lagged examples selected for excess over shifted 95th percentile among nonzero-lag winners. '
        'Group is a six-neuron similarity neighborhood in the selected window, not an inferred discrete community.\n'
        'Responses: original features decoded to Hz using neuron scale and trial baseline; observed and predicted smoothed '
        'with Gaussian sigma 100 ms. Shapes normalized only for plots/comparison. Observed checks are in-sample.\n')
    print(summary.to_string(index=False), flush=True)
    print(f'Saved {output}', flush=True)
