"""Hold the saved nuisance fit fixed while comparing two stretch geometries."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.preprocessing import SplineTransformer
import torch
from omegaconf import OmegaConf

from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction
from src.experiments.reconstruction.cross_session_stretch_averages import average_response


def normalize(values, center=False):
    if center:
        values = values-values.mean(-1, keepdims=True)
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 1e-10)


def original_correction(source):
    folder = source/'latent_residualization'
    frame = pd.read_csv(folder/'joint_coordinates.csv')
    with np.load(folder/'cache/joint_residuals.npz') as data:
        coefficients = data['coefficients']
        levels = data['session_levels']
        spline = SplineTransformer(n_knots=6, degree=3, knots='quantile', include_bias=False, extrapolation='linear')
        spline.fit(np.log1p(frame.firing_rate_hz.to_numpy())[:, None])
        np.testing.assert_allclose(spline.bsplines_[0].t, data['spline_knots'], rtol=0, atol=1e-12)
        design = np.column_stack((frame.session.to_numpy()[:, None] == levels,
                                  spline.transform(np.log1p(frame.firing_rate_hz.to_numpy())[:, None])))
        recovered = data['original']-design @ coefficients
        error = float(np.max(np.abs(recovered-data['residual'])))
        np.testing.assert_allclose(recovered, data['residual'], rtol=1e-5, atol=1e-6)
    return spline, coefficients, levels, error


@torch.inference_mode()
def build_windows(cfg, output):
    source = Path(cfg.source)
    spline, coefficients, levels, error = original_correction(source)
    print(f'Saved residual fit reproduced; max absolute error {error:.3g}', flush=True)
    saved = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    training = OmegaConf.create(saved['config'])
    model = FrozenIdentityReconstruction(training.backbone, **OmegaConf.to_container(training.model)).to(cfg.device).eval()
    model.load_state_dict(saved['model'], strict=True)
    inventory = pd.read_csv(source/'recordings.csv')
    old_frame = pd.read_csv(source/'latent_residualization/joint_coordinates.csv')
    with np.load(source/'latent_residualization/cache/joint_residuals.npz') as data:
        old_features = data['original'].copy()
    frames, latent_means, observed_means, predicted_means, checks = [], [], [], [], []
    for recording in inventory.itertuples():
        session = recording.session
        units = pd.read_csv(source/'recordings'/session/'units.csv')
        trials = pd.read_csv(source/'recordings'/session/'trials.csv')
        with np.load(source/'epochs'/f'epoch_{saved["epoch"]:02d}'/f'{session}_embeddings.npz') as data:
            identities, states = data['static_embeddings'], data['trial_latents']
        n, t = len(units), len(trials)
        features = np.empty((n*t, 256), np.float32)
        for start in range(0, n*t, cfg.decoder_batch_size):
            indices = np.arange(start, min(start+cfg.decoder_batch_size, n*t))
            z = torch.from_numpy(identities[indices//t]).to(cfg.device)
            trial = torch.from_numpy(states[indices % t]).to(cfg.device)
            with torch.autocast(cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                features[indices] = model.decoder[:-1](torch.cat((z, trial), -1)).float().cpu().numpy()
        features = features.reshape(n, t, -1)
        previous = old_frame[old_frame.session.eq(session)]
        neuron = pd.Index(units.id).get_indexer(previous.unit_id)
        difference = features[neuron, previous.trial_row.to_numpy()]-old_features[previous.index]
        checks.append(dict(session=session, sampled_feature_max_error=float(np.abs(difference).max()),
                           sampled_feature_rms_error=float(np.sqrt(np.mean(difference**2))), residual_fit_max_error=error))
        # Same original decoder as before; residual vectors are never fed to the decoder.
        prediction = features @ saved['model']['decoder.4.weight'].numpy().T + saved['model']['decoder.4.bias'].numpy()
        with np.load(source/'cache'/f'{session}.npz') as data:
            counts = data['counts'].transpose(1, 0, 2).astype(np.float32)
            factor = round(training.data.response_bin_s/training.data.bin_size_s)
            raw = counts.reshape(n, t, -1, factor).sum(-1)/training.data.response_bin_s
            prediction = prediction*data['scale_hz'][:, None, None]+data['baseline_hz'].T[..., None]
            rates = raw.mean(-1)
            valid = counts.sum(-1) >= cfg.minimum_spikes
        session_coefficient = coefficients[np.flatnonzero(levels == session)[0]]
        basis = spline.transform(np.log1p(rates).reshape(-1, 1)).reshape(n, t, -1)
        residual = features-session_coefficient-basis @ coefficients[len(levels):]
        stored = trials.stored_trial_index.to_numpy(dtype=int)
        if np.any(np.diff(stored) <= 0):
            raise ValueError('Original trial indices must be strictly increasing')
        length = stored[-1]-stored[0]+1
        positions = stored-stored[0]
        mask = np.zeros((n, length), bool); mask[:, positions] = valid
        arrays = {}
        for name, value in [('latent', residual), ('observed', raw), ('predicted', prediction)]:
            arrays[name] = np.zeros((n, length, value.shape[-1]), np.float32)
            arrays[name][:, positions] = value
        starts = np.arange(0, length-cfg.window_trials+1, cfg.window_step)
        if session == cfg.reference_session:
            starts = np.unique(np.r_[starts, cfg.reference_start_trial-stored[0]])
        before = sum(len(frame) for frame in frames)
        for start in starts:
            current = mask[:, start:start+cfg.window_trials]
            good = (current.sum(1) >= cfg.minimum_valid_trials) & (current.reshape(n, 4, 5).sum(-1) >= cfg.minimum_valid_per_block).all(1)
            selected = np.flatnonzero(good)
            means = {name: average_response(value[:, start:start+cfg.window_trials], current)[good] for name, value in arrays.items()}
            frame = pd.DataFrame(dict(session=session, animal=str(recording.recording_id).split('_')[0],
                unit_id=units.id.to_numpy()[good], neuron_row=selected, cell_type=units.label.replace({'Unlabeled':'Untagged'}).to_numpy()[good],
                region=units.ccf_acronym.to_numpy()[good], first_trial=int(stored[0]+start), last_trial=int(stored[0]+start+cfg.window_trials-1),
                valid_trials=current.sum(1)[good]))
            frames.append(frame); latent_means.append(means['latent'])
            observed_means.append(gaussian_filter1d(means['observed'], 1, axis=-1))
            predicted_means.append(gaussian_filter1d(means['predicted'], 1, axis=-1))
        print(f'{session}: {sum(len(frame) for frame in frames)-before:,} eligible stretches', flush=True)
    frame = pd.concat(frames, ignore_index=True)
    frame['neuron_index'] = pd.factorize(pd.MultiIndex.from_frame(frame[['session','unit_id']]), sort=True)[0]
    latent, observed, predicted = map(np.concatenate, [latent_means, observed_means, predicted_means])
    if not all(np.isfinite(value).all() for value in [latent, observed, predicted]):
        raise ValueError('Nonfinite averaged representations')
    frame.to_csv(output/'candidate_windows.csv', index=False)
    pd.DataFrame(checks).to_csv(output/'correction_verification.csv', index=False)
    np.savez_compressed(output/'cache/window_means.npz', residual=latent, observed_hz=observed, reconstructed_hz=predicted)
    return frame, latent, observed, predicted


def best_distinct_neurons(scores, eligible, neuron, k):
    maximum = np.full(neuron.max()+1, -np.inf)
    indices = np.flatnonzero(eligible)
    np.maximum.at(maximum, neuron[indices], scores[indices])
    winners = np.full(len(maximum), -1, dtype=int)
    tied = indices[scores[indices] == maximum[neuron[indices]]]
    np.maximum.at(winners, neuron[tied], tied)
    order = np.argsort(-maximum, kind='stable')
    return winners[order[maximum[order] > -np.inf]][:k]


def select_anchors(frame, cfg, rng):
    chosen = []
    for session, rows in frame.groupby('session').indices.items():
        units = rng.permutation(frame.iloc[rows].neuron_index.unique())
        selected = []
        for turn in range(cfg.anchors_per_session):
            neuron = units[turn % len(units)]
            eligible = frame.index[frame.neuron_index.eq(neuron)].to_numpy()
            for prior in selected:
                if frame.neuron_index.iloc[prior] == neuron:
                    eligible = eligible[(frame.first_trial.to_numpy()[eligible] > frame.last_trial.iloc[prior]) |
                                        (frame.last_trial.to_numpy()[eligible] < frame.first_trial.iloc[prior])]
            if len(eligible):
                selected.append(int(rng.choice(eligible)))
        chosen.extend(selected)
    return np.array(chosen)


def evaluate(cfg, frame, latent, observed, predicted, output):
    rng = np.random.default_rng(cfg.seed)
    representations = {'Residual latent': normalize(latent), 'Reconstructed shape': normalize(predicted, center=True)}
    observed_shape = normalize(observed, center=True)
    anchors = select_anchors(frame, cfg, rng)
    frame.iloc[anchors].assign(candidate_index=anchors).to_csv(output/'anchors.csv', index=False)
    reference_ids = pd.read_csv(cfg.reference_group).id.to_numpy()
    reference = np.flatnonzero(frame.session.eq(cfg.reference_session) & frame.first_trial.eq(cfg.reference_start_trial) & frame.unit_id.isin(reference_ids))
    if len(reference) != len(reference_ids):
        raise ValueError('Reference group does not match candidate windows')
    queries = [(str(index), np.array([index])) for index in anchors]+[('Reference group', reference)]
    neuron = frame.neuron_index.to_numpy()
    session = frame.session.to_numpy(); animal = frame.animal.to_numpy()
    starts, ends = frame.first_trial.to_numpy(), frame.last_trial.to_numpy()
    pair_rows, summary_rows, selections = [], [], {}
    for query_number, (query, indices) in enumerate(queries):
        anchor = frame.iloc[indices[0]]
        raw_anchor = normalize(observed_shape[indices].mean(0))
        raw_scores = observed_shape @ raw_anchor
        permitted = ~np.isin(neuron, neuron[indices])
        permitted &= ~((session == anchor.session) & (starts <= anchor.last_trial) & (ends >= anchor.first_trial))
        for scope in ['Unrestricted', 'Cross-session']:
            eligible = permitted & ((session != anchor.session) if scope == 'Cross-session' else True)
            candidate_by_unit = {int(unit): rows for unit, rows in frame.loc[eligible].groupby('neuron_index').groups.items()}
            eligible_units = np.array(list(candidate_by_unit))
            sets = {}
            for method, values in representations.items():
                reference_vector = normalize(latent[indices].mean(0)) if method == 'Residual latent' else normalize(values[indices].mean(0))
                scores = values @ reference_vector
                sets[method] = best_distinct_neurons(scores, eligible, neuron, cfg.neighbors)
            random_sets = []
            for repeat in range(cfg.random_repeats):
                units = rng.choice(eligible_units, cfg.neighbors, replace=False)
                random_sets.append(np.array([rng.choice(candidate_by_unit[int(unit)]) for unit in units]))
            sets['Random'] = np.concatenate(random_sets)
            for method, selected in sets.items():
                controls = []
                for rank, index in enumerate(selected, 1):
                    other = np.asarray(candidate_by_unit[int(neuron[index])])
                    other = other[(ends[other] < starts[index]) | (starts[other] > ends[index])]
                    control = float(np.median(raw_scores[other])) if len(other) else np.nan
                    controls.append(control)
                    pair_rows.append(dict(query=query, anchor_session=anchor.session, scope=scope, method=method, rank=rank,
                        candidate_index=int(index), observed_shape_r=float(raw_scores[index]), other_windows_r=control,
                        **frame.iloc[index].to_dict()))
                summary_rows.append(dict(query=query, anchor_session=anchor.session, anchor_animal=anchor.animal, scope=scope, method=method,
                    median_observed_shape_r=float(np.median(raw_scores[selected])),
                    median_other_windows_r=float(np.nanmedian(controls)),
                    median_window_gain=float(np.nanmedian(raw_scores[selected]-controls)),
                    same_session_fraction=float(np.mean(session[selected] == anchor.session)),
                    same_animal_fraction=float(np.mean(animal[selected] == anchor.animal)),
                    sessions=int(len(np.unique(session[selected]))), animals=int(len(np.unique(animal[selected]))),
                    own_reconstruction_r=float(raw_anchor @ normalize(representations['Reconstructed shape'][indices].mean(0)))))
                if query == 'Reference group':
                    selections[(scope, method)] = selected[:cfg.neighbors]
        if query_number % 40 == 0:
            print(f'Evaluated {query_number}/{len(queries)} anchors', flush=True)
    metrics, members = pd.DataFrame(summary_rows), pd.DataFrame(pair_rows)
    metrics.to_csv(output/'anchor_metrics.csv', index=False)
    members.to_csv(output/'neighbor_members.csv', index=False)
    reference_members = members[members['query'].eq('Reference group') & members.method.ne('Random')]
    reference_members.to_csv(output/'reference_group_members.csv', index=False)
    return metrics, reference, selections


def run(cfg):
    output = Path(cfg.output)
    if cfg.window_trials != 20:
        raise ValueError('This comparison preserves the established four-by-five-trial coverage rule')
    output.mkdir(parents=True, exist_ok=False); (output/'cache').mkdir()
    OmegaConf.save(cfg, output/'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    frame, latent, observed, predicted = build_windows(cfg, output)
    metrics, reference, selections = evaluate(cfg, frame, latent, observed, predicted, output)
    from src.experiments.reconstruction.stretch_neighbor_comparison_plots import plot_results
    plot_results(cfg, frame, observed, predicted, metrics, reference, selections, output)
    numeric = ['median_observed_shape_r','median_other_windows_r','median_window_gain','same_session_fraction','same_animal_fraction']
    summary = metrics[metrics['query'].ne('Reference group')].groupby(['scope','method'])[numeric].median()
    summary.to_csv(output/'summary.csv')
    (output/'methods.txt').write_text(
        'Same frozen checkpoint and original session-offset + shared six-knot cubic log1p(FR) correction. '
        'Saved spline knots and coefficients are verified against the original 96,373 residuals; no nuisance coefficients refitted. '
        'The spline basis is reconstructed from the exact original rate sample and its knots checked. Original CUDA bfloat16 feature extraction.\n'
        'Full-session joint features are corrected with the saved session coefficient and shared rate spline. '
        'No per-neuron centering, population subtraction, whitening, or additional session-specific fitting.\n'
        'Same 20-original-trial candidates as previous analysis, step5, ≥16 eligible trials total and ≥3 per five-trial block; '
        'eligible neuron-trial has ≥2 spikes. Original gaps preserved. Means taken before normalization; no temporal-trajectory matching.\n'
        'Residual-latent neighbors: cosine between mean corrected 256D vectors. Reconstructed-shape neighbors: '
        'mean original decoded responses in Hz, Gaussian sigma100ms, subtract temporal mean and L2 normalize; cosine equals Pearson shape correlation. '
        'Both are evaluated against analogously smoothed averages of observed rates. Residuals are never decoded.\n'
        'Balanced random anchors: target20 per session, cycle through distinct randomly selected neurons, nonoverlapping windows when reusing a neuron. '
        'Evaluation is also repeated for the original six-neuron group. For that group, residual template is mean residual vector; '
        'observed and reconstructed templates weight each neuron’s normalized trial-average shape equally.\n'
        'Ten distinct donor neurons; best eligible stretch per neuron. Exclude anchor neurons completely, plus same-session windows overlapping '
        'the anchor trial interval. Cross-session excludes the anchor session entirely. Random control: ten repetitions of ten uniformly sampled '
        'distinct eligible neurons, one uniformly sampled window each. Other-window control: median response agreement for all nonoverlapping '
        'eligible windows of each selected donor neuron. Summaries first aggregate over neighbors, then anchors.\n'
        'Model and nuisance fit use these recordings; readouts and matching are exploratory, not independent held-out denoising validation. '
        'Same-session donors share trial encoders and session identity. Pair counts are not independent biological replicates. '
        'Results compare geometries, not a causal or clustering-generalization test.\n')
    print(summary.to_string(), flush=True)
    print(f'Saved {output}', flush=True)
