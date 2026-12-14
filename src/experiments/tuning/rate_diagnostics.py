"""Frozen-model diagnostics of sparse views, contrastive gradients, and spike thinning."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from omegaconf import OmegaConf

from src.common.checkpoints import checkpoint_identity, load_model
from src.data.dataset import RecordingView, selection_options
from src.data.io import require_compute
from src.training.sampling import pair_indices, sample_pair
from src.training.contrastive import symmetric_nuclr_loss

GROUPS = ('low', 'medium', 'high')


def anchor_losses(a, b, rows_a, rows_b, temperature):
    """The production symmetric DCL objective, retaining one scalar per anchor."""
    cross = a.float() @ b.float().T / temperature
    same_a, same_b = a.float() @ a.float().T / temperature, b.float() @ b.float().T / temperature
    positive = cross[rows_a, rows_b]
    ca, cb = cross[rows_a].clone(), cross.T[rows_b].clone()
    aa, bb = same_a[rows_a].clone(), same_b[rows_b].clone()
    indices = torch.arange(len(rows_a), device=a.device)
    ca[indices, rows_b] = cb[indices, rows_a] = -torch.inf
    aa[indices, rows_a] = bb[indices, rows_b] = -torch.inf
    return -positive + .5 * (torch.logsumexp(torch.cat([ca, aa], 1), 1)
                             + torch.logsumexp(torch.cat([cb, bb], 1), 1))


def directional_metrics(a, b, rows_a, rows_b):
    similarities = (a[rows_a] @ b.T).float()
    index = torch.arange(len(rows_a), device=a.device)
    positive = similarities[index, rows_b]
    equal = torch.isclose(similarities, positive[:, None], atol=1e-6, rtol=0)
    greater = similarities > positive[:, None] + 1e-6
    ties = equal.sum(1)
    accuracy = (greater.sum(1) == 0).float() / ties
    rank = greater.sum(1).float() + (ties + 1) / 2
    negative = similarities.clone()
    negative[index, rows_b] = -torch.inf
    negative_mean = (similarities.sum(1) - positive) / (len(b) - 1)
    return dict(retrieval=accuracy, rank_fraction=(rank - 1) / (len(b) - 1),
                positive_cosine=positive, mean_negative_cosine=negative_mean,
                margin=positive - negative.max(1).values, excess_cosine=positive - negative_mean)


def pair_metrics(first, second, ra, rb):
    forward = directional_metrics(first.projection, second.projection, ra, rb)
    backward = directional_metrics(second.projection, first.projection, rb, ra)
    result = {key: .5 * (forward[key] + backward[key]) for key in forward}
    e1, e2 = F.normalize(first.embedding, dim=-1), F.normalize(second.embedding, dim=-1)
    ea, eb = directional_metrics(e1, e2, ra, rb), directional_metrics(e2, e1, rb, ra)
    for key in ('positive_cosine', 'excess_cosine', 'retrieval'):
        result[f'embedding_{key}'] = .5 * (ea[key] + eb[key])
    return {key: value.detach().cpu().numpy() for key, value in result.items()}


def parameter_gradient(loss, parameters):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True)
    return torch.cat([gradient.detach().flatten() for gradient in gradients])


def cosine(a, b):
    denominator = a.norm() * b.norm()
    return float((a @ b / denominator).item()) if denominator > 1e-20 else np.nan


def gradient_diagnostics(model, losses, frame, cfg, rng, previous):
    parameters = tuple(model.parameters())
    total = parameter_gradient(losses.mean(), parameters)
    total_norm = float(total.norm())
    rows, anchors, vectors = [], [], {}
    reconstructed = torch.zeros_like(total)
    for group in GROUPS:
        indices = np.flatnonzero(frame.rate_group.eq(group))
        if not len(indices):
            continue
        mean_gradient = parameter_gradient(losses[indices].mean(), parameters)
        contribution = mean_gradient * len(indices) / len(frame)
        reconstructed += contribution
        vectors[group] = mean_gradient
        chosen = rng.choice(indices, size=min(len(indices), int(cfg.gradient_anchors_per_group)), replace=False)
        individual = []
        for index in chosen:
            vector = parameter_gradient(losses[int(index)], parameters)
            individual.append(vector)
            anchors.append(dict(rate_group=group, unit_id=frame.unit_id.iloc[index],
                                loss=float(losses[index].detach()), gradient_norm=float(vector.norm()),
                                cosine_to_total=cosine(vector, total),
                                firing_rate_hz=frame.firing_rate_hz.iloc[index],
                                either_silent=bool(frame.either_silent.iloc[index])))
        stack = torch.stack(individual)
        sampled_norms = stack.norm(dim=1)
        cancellation = float(stack.mean(0).norm() / sampled_norms.mean().clamp_min(1e-20))
        pair_cosines = [cosine(individual[i], individual[j]) for i in range(len(individual)) for j in range(i)]
        prior = previous.get(group)
        rows.append(dict(rate_group=group, anchors=len(indices), anchor_fraction=len(indices) / len(frame),
                         mean_anchor_loss=float(losses[indices].mean().detach()),
                         group_mean_gradient_norm=float(mean_gradient.norm()),
                         contribution_norm=float(contribution.norm()), total_gradient_norm=total_norm,
                         contribution_along_total=float(contribution @ total / total.square().sum().clamp_min(1e-20)),
                         cosine_to_total=cosine(mean_gradient, total),
                         sampled_anchor_norm_mean=float(sampled_norms.mean()),
                         sampled_cancellation_ratio=cancellation,
                         sampled_anchor_cosine=float(np.mean(pair_cosines)) if pair_cosines else np.nan,
                         previous_pair_cosine=cosine(mean_gradient, prior.to(mean_gradient.device)) if prior is not None else np.nan))
        previous[group] = mean_gradient.cpu()
    torch.testing.assert_close(reconstructed, total, atol=2e-5, rtol=2e-4)
    for row in rows:
        for other, vector in vectors.items():
            row[f'cosine_to_{other}_group'] = cosine(vectors[row['rate_group']], vector)
    return rows, anchors


@torch.no_grad()
def thinning_diagnostics(model, sample, frame, baseline, cfg, rng):
    eligible = np.flatnonzero(frame.rate_group.eq('high') & frame.count_a.gt(0) & frame.count_b.gt(0))
    selected = rng.choice(eligible, size=min(len(eligible), int(cfg.thinning_anchors)), replace=False)
    rows = []
    for index in selected:
        ra, rb = int(sample.anchor_rows_a[index]), int(sample.anchor_rows_b[index])
        for keep in cfg.thinning_keep:
            metadata = dict(unit_id=int(frame.unit_id.iloc[index]), firing_rate_hz=frame.firing_rate_hz.iloc[index],
                            keep_fraction=float(keep), expected_rate_hz=float(keep) * frame.firing_rate_hz.iloc[index])
            if keep == 1:
                metrics = {name: values[index] for name, values in baseline.items()}
                count_a, count_b = frame.count_a.iloc[index], frame.count_b.iloc[index]
            else:
                wa, wb = sample.window_a.copy(), sample.window_b.copy()
                wa[ra] = rng.binomial(wa[ra].astype(int), float(keep))
                wb[rb] = rng.binomial(wb[rb].astype(int), float(keep))
                count_a, count_b = wa[ra].sum(), wb[rb].sum()
                first = model(torch.as_tensor(wa, device=cfg.device))
                second = model(torch.as_tensor(wb, device=cfg.device))
                metrics = {name: values[0] for name, values in pair_metrics(first, second,
                    torch.tensor([ra], device=cfg.device), torch.tensor([rb], device=cfg.device)).items()}
            rows.append(dict(**metadata, count_a=count_a, count_b=count_b,
                             either_silent=bool(count_a == 0 or count_b == 0), **metrics))
    return rows


def summarize(output):
    frame = pd.read_csv(output / 'anchor_observations.csv')
    columns = ['retrieval', 'chance', 'rank_fraction', 'positive_cosine', 'mean_negative_cosine',
               'excess_cosine', 'margin', 'embedding_positive_cosine', 'embedding_excess_cosine',
               'embedding_retrieval', 'either_silent', 'both_silent', 'loss']
    # Repeated windows are first averaged within a neuron, then within a recording.
    units = frame.groupby(['recording', 'animal', 'unit_id', 'rate_group'], observed=True)[columns].mean().reset_index()
    units.to_csv(output / 'neuron_summary.csv', index=False)
    sessions = units.groupby(['recording', 'animal', 'rate_group'], observed=True)[columns].mean().reset_index()
    sessions['neurons'] = units.groupby(['recording', 'animal', 'rate_group']).size().to_numpy()
    sessions.to_csv(output / 'recording_summary.csv', index=False)
    summary = sessions.groupby('rate_group')[columns].mean().reindex(GROUPS)
    summary.to_csv(output / 'rate_group_summary.csv')
    active = frame.loc[~frame.either_silent.astype(bool)]
    active_summary = active.groupby(['recording', 'unit_id', 'rate_group'])[columns].mean().reset_index()
    active_summary = active_summary.groupby(['recording', 'rate_group'])[columns].mean().reset_index()
    active_summary.to_csv(output / 'active_pair_recording_summary.csv', index=False)
    nonoverlap = frame.loc[~frame.overlapping.astype(bool)]
    nonoverlap = nonoverlap.groupby(['recording', 'unit_id', 'rate_group'])[columns].mean().reset_index()
    nonoverlap = nonoverlap.groupby(['recording', 'rate_group'])[columns].mean().reset_index()
    nonoverlap.to_csv(output / 'nonoverlap_recording_summary.csv', index=False)
    gradients = pd.read_csv(output / 'group_gradients.csv')
    gradients.groupby(['recording', 'rate_group', 'mode']).mean(numeric_only=True).to_csv(output / 'gradient_recording_summary.csv')
    thinning = pd.read_csv(output / 'thinning_observations.csv')
    thinning.groupby(['recording', 'keep_fraction']).mean(numeric_only=True).to_csv(output / 'thinning_recording_summary.csv')
    print('Equal-recording summary (neurons equally weighted within each recording):', flush=True)
    print(summary[['retrieval', 'chance', 'either_silent', 'embedding_excess_cosine', 'loss']].to_string(), flush=True)


def run(cfg):
    require_compute()
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    torch.manual_seed(int(cfg.seed))
    rng = np.random.default_rng(int(cfg.seed))
    model, training, checkpoint = load_model(cfg.checkpoint, device=cfg.device)
    del checkpoint
    sampling = OmegaConf.create(training['sampling'])
    if not training['loss']['decoupled'] or not training['loss']['full_denominator']:
        raise ValueError('Diagnostics require the existing decoupled full-denominator objective')
    cfg.checkpoint_identity = checkpoint_identity(cfg.checkpoint)
    cfg.anchor_weighting = dict(threshold_hz=training['loss'].get('low_rate_threshold_hz', 1.),
                                weight=training['loss'].get('low_rate_weight', 1.))
    cfg.gradient_mode = 'Full-parameter float32 gradients in eval and train/dropout modes on matching pairs; before clipping/Adam, no optimizer updates'
    cfg.aggregation = 'Neuron means within recording, then equal recording means; observations are from encoder pretraining recordings'
    cfg.thinning_protocol = 'One high-rate anchor thinned independently in both views; all other input spike trains unchanged; population attention can propagate changes'
    OmegaConf.save(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)), output / 'config.yaml')
    keys = [tuple(key) for key in json.loads((Path(cfg.training_run) / 'cohort.json').read_text())['recording_keys']]
    saved_manifest = pd.read_csv(Path(cfg.training_run) / 'data_manifest.csv')
    all_anchors, all_groups, all_individual, all_thinning, inventory_rows, unit_rows = [], [], [], [], [], []
    for session_index, key in enumerate(keys):
        recording_key = '/'.join(key)
        view = RecordingView(recording_key, selection_options(training['data']))
        try:
            source_row = saved_manifest.loc[saved_manifest.id.eq(view.recording.info['id'])].iloc[0]
            if source_row.source_identity != view.recording.identity or int(source_row.n_units) != view.n_units:
                raise ValueError('Recording provenance or selected unit count changed since pretraining')
            rates = view.firing_rates_hz
            groups = np.asarray(GROUPS)[np.searchsorted(np.asarray(cfg.rate_boundaries_hz), rates, side='right')]
            units = view.units[['id', 'global_unit_id', 'label', 'ccf_acronym']].copy()
            units = units.assign(recording=recording_key, animal=key[0], firing_rate_hz=rates, rate_group=groups)
            unit_rows.append(units)
            indices = pair_indices({key: view}, [key], rng, sampling, random_offset=True)
            indices = indices[:int(cfg.pairs_per_recording)]
            inventory_rows.append(dict(recording=recording_key, animal=key[0], units=view.n_units,
                eligible_duration_s=np.diff(view.source_intervals, axis=1).sum(), pairs=len(indices),
                **{f'{group}_neurons': int((groups == group).sum()) for group in GROUPS}))
            previous = {'eval': {}, 'train_dropout': {}}
            for pair_index, pair in enumerate(indices):
                sample = sample_pair(view, pair, sampling, unit_dropout=True)
                wa, wb = (torch.as_tensor(window, device=cfg.device) for window in (sample.window_a, sample.window_b))
                ra, rb = (torch.as_tensor(rows, device=cfg.device) for rows in (sample.anchor_rows_a, sample.anchor_rows_b))
                needs_gradient = pair_index < int(cfg.gradient_pairs)
                with torch.set_grad_enabled(needs_gradient):
                    first, second = model(wa), model(wb)
                    losses = anchor_losses(first.projection, second.projection, ra, rb, training['loss']['temperature'])
                baseline = pair_metrics(first, second, ra, rb)
                unit_indices = sample.anchor_units
                count_a, count_b = sample.window_a[sample.anchor_rows_a].sum(1), sample.window_b[sample.anchor_rows_b].sum(1)
                common = dict(recording=recording_key, animal=key[0], pair=pair_index)
                frame = pd.DataFrame(dict(**common, unit_id=view.units.id.to_numpy()[unit_indices],
                    rate_group=groups[unit_indices], firing_rate_hz=rates[unit_indices],
                    start_a_s=sample.starts[0], start_b_s=sample.starts[1], pair_seed=pair.seed,
                    overlapping=bool(abs(sample.starts[1] - sample.starts[0]) < sampling.duration),
                    count_a=count_a, count_b=count_b, either_silent=(count_a == 0) | (count_b == 0),
                    both_silent=(count_a == 0) & (count_b == 0),
                    chance=.5 * (1 / len(sample.units_a) + 1 / len(sample.units_b)),
                    loss=losses.detach().cpu().numpy(), **baseline))
                all_anchors.append(frame)
                weights = torch.as_tensor(np.where(frame.firing_rate_hz < cfg.anchor_weighting.threshold_hz,
                                                    cfg.anchor_weighting.weight, 1.), device=cfg.device, dtype=torch.float32)
                normalized_weights = weights * len(weights) / weights.sum()
                if needs_gradient:
                    # Verify per-anchor reduction against the exact training implementation.
                    reference = symmetric_nuclr_loss(first.projection[None], second.projection[None], ra[None], rb[None],
                        torch.ones_like(ra[None], dtype=torch.bool),
                        torch.ones((1, len(sample.units_a)), dtype=torch.bool, device=cfg.device),
                        torch.ones((1, len(sample.units_b)), dtype=torch.bool, device=cfg.device),
                        temperature=training['loss']['temperature'],
                        anchor_weights=weights[None])[0]
                    torch.testing.assert_close((losses * normalized_weights).mean(), reference, atol=2e-6, rtol=2e-6)
                    del reference
                    # Use a separate RNG so this diagnostic does not change subsequent data/thinning samples.
                    gradient_rng = np.random.default_rng(pair.seed + 1)
                    group_rows, individual_rows = gradient_diagnostics(model, losses * normalized_weights, frame, cfg, gradient_rng, previous['eval'])
                    all_groups.extend([dict(**common, mode='eval', **row) for row in group_rows])
                    all_individual.extend([dict(**common, mode='eval', **row) for row in individual_rows])
                del first, second, losses, wa, wb
                if needs_gradient:
                    model.train()
                    torch.manual_seed(pair.seed)
                    first = model(torch.as_tensor(sample.window_a, device=cfg.device))
                    second = model(torch.as_tensor(sample.window_b, device=cfg.device))
                    losses = anchor_losses(first.projection, second.projection, ra, rb, training['loss']['temperature'])
                    gradient_rng = np.random.default_rng(pair.seed + 1)
                    group_rows, individual_rows = gradient_diagnostics(model, losses * normalized_weights, frame, cfg, gradient_rng, previous['train_dropout'])
                    all_groups.extend([dict(**common, mode='train_dropout', **row) for row in group_rows])
                    all_individual.extend([dict(**common, mode='train_dropout', **row) for row in individual_rows])
                    del first, second, losses
                    model.eval()
                if pair_index < int(cfg.thinning_pairs):
                    all_thinning.extend([dict(**common, **row) for row in thinning_diagnostics(model, sample, frame, baseline, cfg, rng)])
            pd.concat(all_anchors, ignore_index=True).to_csv(output / 'anchor_observations.csv', index=False)
            pd.DataFrame(all_groups).to_csv(output / 'group_gradients.csv', index=False)
            pd.DataFrame(all_individual).to_csv(output / 'individual_gradients.csv', index=False)
            pd.DataFrame(all_thinning).to_csv(output / 'thinning_observations.csv', index=False)
            pd.DataFrame(inventory_rows).to_csv(output / 'recording_inventory.csv', index=False)
            pd.concat(unit_rows, ignore_index=True).to_csv(output / 'unit_inventory.csv', index=False)
            print(f'{session_index + 1}/{len(keys)} {recording_key}: {view.n_units} neurons, {len(indices)} pairs complete.', flush=True)
        finally:
            view.close()
    summarize(output)
    from src.experiments.tuning.rate_diagnostics_plot import plot_results
    plot_results(output, cfg)
    print(f'Saved diagnostics to {output}', flush=True)
