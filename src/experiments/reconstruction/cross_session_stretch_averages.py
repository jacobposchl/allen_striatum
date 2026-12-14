"""Find cross-session latent stretches and compare averages in firing-rate space."""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.experiments.reconstruction.temporal_joint_similarity import extract_session


def shape(curves):
    centered = curves-curves.mean(-1, keepdims=True)
    scale = curves.std(-1, keepdims=True)
    return np.divide(centered, scale, out=np.full_like(centered, np.nan), where=scale > 1e-8)


def window_descriptor(values, valid, cfg):
    """Average latent directions in ordered blocks, keeping original trial gaps."""
    width = cfg.window_trials//cfg.trajectory_blocks
    blocks = np.where(valid[..., None], values, 0).reshape(len(values), cfg.trajectory_blocks, width, -1)
    counts = valid.reshape(len(valid), cfg.trajectory_blocks, width).sum(-1)
    good = (counts >= cfg.minimum_valid_per_block).all(-1) & (valid.sum(-1) >= cfg.minimum_valid_trials)
    means = np.divide(blocks.sum(2), counts[..., None], out=np.zeros_like(blocks[:, :, 0]), where=counts[..., None] > 0)
    flat = means.reshape(len(means), -1)
    norm = np.linalg.norm(flat, axis=-1)
    good &= norm > 1e-8
    return means, good


def average_response(response, valid):
    """Average Hz first: no single-trial z-scoring or amplitude normalization."""
    count = valid.sum(-1)
    means = np.divide(np.where(valid[..., None], response, 0).sum(-2), count[..., None],
                      out=np.full(response.shape[:-2]+(response.shape[-1],), np.nan), where=count[..., None] > 0)
    return means


def build_candidates(cfg):
    inventory = pd.read_csv(Path(cfg.source)/'recordings.csv')
    metadata, trajectories, observations, reconstructions, references = [], [], [], [], []
    session_data = {}
    reference_ids = pd.read_csv(cfg.reference_group).id.to_numpy()
    for recording in inventory.itertuples():
        extraction = OmegaConf.merge(cfg, {'session': recording.session})
        units, trials, stages, valid, responses, times, _ = extract_session(extraction)
        values = stages['Rate + population controlled']
        del stages
        animal = str(recording.recording_id).split('_')[0]
        session_data[recording.session] = dict(units=units, trials=trials, valid=valid, responses=responses, animal=animal)
        starts = np.arange(0, len(trials)-cfg.window_trials+1, cfg.window_step)
        if recording.session == cfg.reference_session:
            reference_start = cfg.reference_start_trial-int(trials.stored_trial_index.iloc[0])
            if reference_start < 0 or reference_start+cfg.window_trials > len(trials):
                raise ValueError('Reference window is outside its session')
            starts = np.unique(np.r_[starts, reference_start])
        before = sum(len(frame) for frame in metadata)
        for start in starts:
            stop = start+cfg.window_trials
            current = valid[:, start:stop]
            means, good = window_descriptor(values[:, start:stop], current, cfg)
            selected = np.flatnonzero(good)
            frame = pd.DataFrame(dict(session=recording.session, animal=animal, neuron_row=selected,
                unit_id=units.id.to_numpy()[selected], cell_type=units.label.replace({'Unlabeled': 'Untagged'}).to_numpy()[selected],
                region=units.ccf_acronym.to_numpy()[selected], start=int(start),
                first_trial=int(trials.stored_trial_index.iloc[start]), last_trial=int(trials.stored_trial_index.iloc[stop-1]),
                valid_trials=current[selected].sum(-1)))
            behavior = trials.iloc[start:stop]
            for field, indicator in [('right_fraction', behavior.animal_response.to_numpy() == 1),
                                     ('reward_fraction', behavior.rewarded.to_numpy() == 1)]:
                frame[field] = (current[selected]*indicator[None]).sum(-1)/frame.valid_trials
            metadata.append(frame)
            trajectories.append(means[good])
            observations.append(average_response(responses['observed'][:, start:stop], current)[good])
            reconstructions.append(average_response(responses['reconstructed'][:, start:stop], current)[good])
            if recording.session == cfg.reference_session and start == reference_start:
                match = np.flatnonzero(np.isin(frame.unit_id, reference_ids))
                references.extend((sum(len(part) for part in metadata[:-1])+match).tolist())
        print(f'{recording.session}: {len(units)} neurons; {sum(len(frame) for frame in metadata)-before:,} eligible stretches', flush=True)
    frame = pd.concat(metadata, ignore_index=True)
    if len(references) != len(reference_ids):
        raise ValueError('Some reference neurons lack adequate trials in the requested window')
    return frame, np.concatenate(trajectories), np.concatenate(observations), np.concatenate(reconstructions), np.array(references), session_data, times


def nearest_units(frame, scores, eligible, k):
    ordered = frame.loc[eligible].assign(similarity=scores[eligible]).sort_values('similarity', ascending=False)
    return ordered.drop_duplicates(['session', 'unit_id']).head(k).index.to_numpy()


def analyze(cfg, frame, trajectories, observed, predicted, references, session_data, output):
    template = trajectories[references].mean(0)
    flat = trajectories.reshape(len(trajectories), -1)
    template_flat = template.ravel()
    scores = flat @ template_flat/(np.linalg.norm(flat, axis=1)*np.linalg.norm(template_flat))
    centered = trajectories-trajectories.mean(1, keepdims=True)
    centered_template = template-template.mean(0, keepdims=True)
    change_scores = centered.reshape(len(centered), -1) @ centered_template.ravel()
    denominator = np.linalg.norm(centered.reshape(len(centered), -1), axis=1)*np.linalg.norm(centered_template)
    change_scores = np.divide(change_scores, denominator, out=np.full(len(scores), np.nan), where=denominator > 1e-8)
    # Equal neuron weighting after each neuron has been averaged over trials in Hz.
    observed_template = shape(shape(observed[references]).mean(0))
    predicted_template = shape(shape(predicted[references]).mean(0))
    frame['latent_similarity'] = scores
    frame['within_stretch_change_similarity'] = change_scores
    frame['mean_observed_vs_reference_r'] = (shape(observed)*observed_template).mean(-1)
    frame['mean_observed_vs_own_reconstruction_r'] = (shape(observed)*shape(predicted)).mean(-1)
    frame['mean_reconstructed_vs_reference_r'] = (shape(predicted)*predicted_template).mean(-1)
    reference_units = frame.iloc[references].unit_id.to_numpy()
    donors = ~(frame.session.eq(cfg.reference_session) & frame.unit_id.isin(reference_units))
    selected = {
        'Original group': references,
        'Unrestricted matches': nearest_units(frame, scores, donors, cfg.neighbors),
        'Other-session matches': nearest_units(frame, scores, frame.session.ne(cfg.reference_session), cfg.neighbors),
    }
    rows, curves, comparisons, permutation_rows = [], [], [], []
    rng = np.random.default_rng(cfg.seed)
    orders = list(permutations(range(cfg.trajectory_blocks)))
    for scope, indices in selected.items():
        for rank, index in enumerate(indices, 1):
            item = frame.iloc[index]
            data = session_data[item.session]
            start, neuron = int(item.start), int(item.neuron_row)
            valid = data['valid'][neuron, start:start+cfg.window_trials]
            raw = data['responses']['observed'][neuron, start:start+cfg.window_trials][valid]
            prediction = data['responses']['reconstructed'][neuron, start:start+cfg.window_trials][valid]
            np.testing.assert_allclose(raw.mean(0), observed[index], rtol=1e-5, atol=1e-5)
            bootstrap = raw[rng.integers(0, len(raw), size=(cfg.bootstrap_repeats, len(raw)))].mean(1)
            lower, upper = np.quantile(bootstrap, [.025, .975], axis=0)
            record = dict(scope=scope, rank=rank, candidate_index=int(index), **item.to_dict())
            # Control for a neuron having a similar average response everywhere in its session.
            alternatives = frame.index[(frame.session == item.session) & (frame.unit_id == item.unit_id) &
                ((frame.start+cfg.window_trials <= start) | (frame.start >= start+cfg.window_trials))].to_numpy()
            record['other_windows_median_response_r'] = float(frame.loc[alternatives, 'mean_observed_vs_reference_r'].median())
            record['response_r_gain_over_other_windows'] = record['mean_observed_vs_reference_r']-record['other_windows_median_response_r']
            permutation_scores = np.array([trajectories[index, list(order)].ravel() @ template_flat /
                (np.linalg.norm(trajectories[index])*np.linalg.norm(template_flat)) for order in orders])
            record['ordered_minus_permuted_median_similarity'] = float(scores[index]-np.median(permutation_scores))
            rows.append(record)
            for order, score in zip(orders, permutation_scores):
                permutation_rows.append(dict(scope=scope, rank=rank, block_order='-'.join(map(str, order)), similarity=score))
            curves.append(dict(scope=scope, rank=rank, observed=raw.mean(0), reconstructed=prediction.mean(0),
                               lower=lower, upper=upper, observed_reference=observed_template, predicted_reference=predicted_template))
        for i, a in enumerate(indices):
            for b in indices[i+1:]:
                comparisons.append(dict(scope=scope, index_a=int(a), index_b=int(b),
                    same_session=frame.session.iloc[a] == frame.session.iloc[b],
                    averaged_observed_shape_r=float(np.mean(shape(observed[a])*shape(observed[b]))),
                    averaged_reconstructed_shape_r=float(np.mean(shape(predicted[a])*shape(predicted[b])))))
    members = pd.DataFrame(rows)
    members.to_csv(output/'group_members.csv', index=False)
    pd.DataFrame(comparisons).to_csv(output/'group_pair_average_agreement.csv', index=False)
    pd.DataFrame(permutation_rows).to_csv(output/'block_order_controls.csv', index=False)
    # One best stretch per eligible neuron makes session composition interpretable.
    ranking = frame.loc[donors].sort_values('latent_similarity', ascending=False).drop_duplicates(['session', 'unit_id'])
    ranking.to_csv(output/'best_stretch_per_neuron.csv', index=False)
    return members, curves, frame.iloc[references], selected


def run(cfg):
    if cfg.window_trials % cfg.trajectory_blocks:
        raise ValueError('Window length must divide into equal trajectory blocks')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output/'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    frame, trajectories, observed, predicted, references, sessions, times = build_candidates(cfg)
    print(f'Searching {len(frame):,} stretches across {len(sessions)} sessions', flush=True)
    members, curves, reference, selected = analyze(cfg, frame, trajectories, observed, predicted, references, sessions, output)
    from src.experiments.reconstruction.cross_session_stretch_plots import plot_results
    plot_results(members, curves, times, sessions, cfg, output)
    summaries = []
    for scope, group in members.groupby('scope', sort=False):
        summaries.append(dict(scope=scope, neurons=len(group), sessions=group.session.nunique(), animals=group.animal.nunique(),
            D1=int(group.cell_type.eq('D1').sum()), D2=int(group.cell_type.eq('D2').sum()),
            untagged=int(group.cell_type.eq('Untagged').sum()), median_latent_similarity=group.latent_similarity.median(),
            median_observed_reference_r=group.mean_observed_vs_reference_r.median(),
            median_observed_own_reconstruction_r=group.mean_observed_vs_own_reconstruction_r.median(),
            median_response_gain_over_other_windows=group.response_r_gain_over_other_windows.median(),
            median_order_advantage=group.ordered_minus_permuted_median_similarity.median()))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'summary.csv', index=False)
    pd.DataFrame([dict(session=name, animal=data['animal'], neurons=len(data['units']),
        usable_trials=int(data['trials'].onset_s.notna().sum()),
        candidate_stretches=int(frame.session.eq(name).sum())) for name, data in sessions.items()]).to_csv(output/'session_inventory.csv', index=False)
    (output/'methods.txt').write_text(
        f'Reference: original six-neuron group in {cfg.reference_session}, stored trials '
        f'{cfg.reference_start_trial}–{cfg.reference_start_trial+cfg.window_trials-1}.\n'
        'Extract full epoch-50 joint features for all 11 sessions, with the same saved fixed-mask trial latents; no retraining.\n'
        'Same coordinates as the preceding temporal analysis: within each session remove neuron means, fit a shared cubic '
        'log1p(FR) spline on neuron-centered features, subtract the trialwise population-mean residual, then L2-normalize vectors. '
        'Nuisance fits are session-specific; no session-specific rotations or whitening. These are relative-state comparisons.\n'
        f'{cfg.window_trials}-original-trial windows every {cfg.window_step} trials; ≥{cfg.minimum_valid_trials} eligible '
        f'neuron-trials with ≥{cfg.minimum_spikes} spikes. Four ordered five-trial block means, ≥3 valid trials per block. '
        'Missing original trials remain gaps. Include the exact reference window in addition to the candidate grid.\n'
        'Reference trajectory is the equal-neuron mean of six block trajectories. Compare flattened ordered 4×256 vectors by cosine. '
        'Keep the best stretch per neuron; unrestricted donors exclude all six reference neurons. Other-session donors exclude the entire reference session. '
        'Nearest matches are descriptive neighborhoods, not inferred clusters or evidence of synchronous cross-session activity.\n'
        'Observe raw 100-ms firing-rate bins, average across eligible trials in each selected stretch, then standardize the final curve for shape comparisons. '
        'Gaussian sigma100ms smoothing commutes with this arithmetic mean. Never normalize individual trials before averaging. '
        'Reference response: equal-neuron mean of standardized per-neuron trial-average curves, standardized again.\n'
        'Plot each neuron’s own observed trial-average and mean original reconstruction in Hz; pointwise percentile bands bootstrap trials. '
        'Bootstrap bands are descriptive, ignore serial dependence, and do not account for window selection. Shape panels show standardization after averaging.\n'
        'Controls: compare each matched neuron against its other nonoverlapping candidate windows; compare the ordered latent score with all 24 '
        'permutations of the four blocks. The former controls stable neuron response shape; the latter distinguishes ordered changes from mean state.\n'
        'All extraction, selection, and observations use these recordings. This is exploratory and is not held-out representation validation. '
        'Shared trial inputs and nuisance subtraction can create similarities. The 4-neuron April 8 session is included but its population correction is less stable.\n')
    print(summary.to_string(index=False), flush=True)
    print(f'Saved {output}', flush=True)
