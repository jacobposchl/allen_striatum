"""Evaluate rate-corrected pre-projector embeddings on matched frozen-model windows."""
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_model, checkpoint_signature
from src.data.dataset import BrainsetsDataset
from src.embeddings.rate_matched_retrieval import retrieval_accuracy
from src.embeddings.rate_residual_diagnostic import KEYS, STAGES, subtract_rate_effect
from src.training.sampling import PairIndex, sample_pair


@torch.inference_mode()
def evaluate_windows(frame, folders, provenance, effects, output):
    torch.set_num_threads(4)
    models, configs = {}, {}
    for name in folders:
        checkpoint = provenance[name]['encoder_checkpoint']
        if checkpoint_signature(checkpoint) != provenance[name]['encoder_signature']:
            raise ValueError('Checkpoint changed since the saved embedding analysis')
        model, config, saved = load_model(checkpoint, 'cuda')
        if saved['epoch'] != 10 or model.rate_compression_power:
            raise ValueError('Expected original-input frozen ten-epoch encoders')
        if saved['data_fingerprint'] != provenance[name]['data_fingerprint']:
            raise ValueError('Saved embeddings and checkpoint use different data')
        models[name], configs[name] = model, config
    for field in ['data', 'sampling', 'model']:
        if configs['Original'][field] != configs['Rate-matched'][field]:
            raise ValueError(f'Models differ in {field}')
    cfg = OmegaConf.create(configs['Original'])
    dataset = BrainsetsDataset(cfg.data, cfg.get('cohort'))
    if dataset.fingerprint != provenance['Original']['data_fingerprint']:
        raise ValueError('Dataset changed')
    prior = folders['Rate-matched'].parent/'retrieval_evaluation'
    pairs = pd.read_csv(prior/'window_pairs.csv')
    reference = pd.read_csv(prior/'unit_retrieval.csv')
    pair_counts = pairs.groupby('recording_id').size()
    if not pair_counts.eq(12).all() or set(pair_counts.index) != set(frame.recording_id):
        raise ValueError('Expected 12 previously evaluated pairs for every selected recording')
    cache = {name: np.full((12, 2, len(frame), 128), np.nan, dtype=np.float32) for name in models}
    target = pd.MultiIndex.from_frame(frame[KEYS])
    unit_tables = []
    for key in dataset.keys():
        view = dataset.load_session(*key)
        try:
            recording = view.recording.path.stem
            selected = pairs.loc[pairs.recording_id.eq(recording)]
            if not len(selected):
                continue
            source = view.units[KEYS[1:]].assign(recording_id=recording)[KEYS]
            rows = target.get_indexer(pd.MultiIndex.from_frame(source))
            if (rows < 0).any() or len(np.unique(rows)) != view.n_units:
                raise ValueError('Window unit identities do not match saved neuron embeddings')
            log_rate = np.log10(frame.iloc[rows].sampled_firing_rate_hz.to_numpy())
            recording_rates = np.log2(np.maximum(view.firing_rates_hz, .1))
            candidates = abs(recording_rates[:, None]-recording_rates[None, :]) <= .5
            eligible = candidates.sum(1) >= 3
            all_candidates = np.ones_like(candidates)
            scores = {(name, stage): [] for name in models for stage in (*STAGES, 'Projector reference')}
            for pair_number, pair in enumerate(selected.itertuples()):
                if abs(pair.start_a-pair.start_b) < pair.duration_s-1e-8 or pair.duration_s != cfg.sampling.duration:
                    raise ValueError('Window pair overlaps or has wrong duration')
                sample = sample_pair(view, PairIndex(key, pair.start_a, pair.start_b, 0), cfg.sampling,
                                     unit_dropout=False)
                if not np.array_equal(sample.units_a, np.arange(view.n_units)) or not np.array_equal(sample.units_a, sample.units_b):
                    raise ValueError('Unexpected population selection/order')
                tensor = torch.from_numpy(np.stack([sample.window_a, sample.window_b])).to('cuda')
                for name, model in models.items():
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        result = model(tensor)
                    values = result.embedding.float().cpu().numpy()
                    cache[name][pair_number][:, rows] = values
                    for stage in (*STAGES, 'Projector reference'):
                        corrected = (result.projection.float().cpu().numpy() if stage == 'Projector reference'
                                     else subtract_rate_effect(values.astype(float), log_rate, effects[name][stage]))
                        norms = np.linalg.norm(corrected, axis=-1, keepdims=True)
                        if not np.isfinite(corrected).all() or not (norms > 0).all():
                            raise ValueError('Invalid window embeddings')
                        corrected = corrected/norms
                        similarity = corrected[0] @ corrected[1].T
                        scores[name, stage].append(np.stack([retrieval_accuracy(similarity, all_candidates),
                                                            retrieval_accuracy(similarity, candidates)]))
            for (name, stage), observed in scores.items():
                accuracy = np.mean(observed, axis=0)
                table = frame.iloc[rows][KEYS+['animal', 'session_label']].copy()
                table = table.assign(model=name, stage=stage, all_accuracy=accuracy[0],
                                     all_chance=1/view.n_units, matched_candidates=candidates.sum(1),
                                     matched_eligible=eligible,
                                     matched_accuracy=np.where(eligible, accuracy[1], np.nan),
                                     matched_chance=np.where(eligible, 1/candidates.sum(1), np.nan))
                if stage == 'Projector reference':
                    previous = reference.loc[reference.model.eq(name) & reference.recording_id.eq(recording)]
                    previous = previous.set_index('source_unit_row').loc[table.source_unit_row]
                    for field in ['all_accuracy', 'matched_accuracy']:
                        if not np.allclose(table[field], previous[field], equal_nan=True, atol=1e-7):
                            raise ValueError('Re-extracted projector retrieval differs from the prior evaluation')
                else:
                    unit_tables.append(table)
            print(f'Retrieval: {recording}, {view.n_units} units; prior projector scores reproduced', flush=True)
        finally:
            view.close()
    if any(not np.isfinite(values).all() for values in cache.values()):
        raise ValueError('Some neurons have no matching-window embeddings')
    np.savez_compressed(output/'cache'/'window_embeddings.npz', **cache)
    table = pd.concat(unit_tables, ignore_index=True)
    summary = table.groupby(['model', 'stage'], sort=False).agg(
        neurons=('source_unit_row', 'size'), matched_neurons=('matched_eligible', 'sum'),
        all_accuracy=('all_accuracy', 'mean'), all_chance=('all_chance', 'mean'),
        matched_accuracy=('matched_accuracy', 'mean'), matched_chance=('matched_chance', 'mean')).reset_index()
    table.to_csv(output/'unit_retrieval.csv', index=False)
    summary.to_csv(output/'retrieval_summary.csv', index=False)
    return summary
