"""Average cached event-informed trial embeddings by neuron and behavioral condition."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from umap import UMAP

from .bout_event_peak_timing import peak_timing
from .bout_input_embedding_views import draw


def run(cfg):
    source, peak_source, output = Path(cfg.source), Path(cfg.peak_source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    units, trials = pd.read_csv(source/'units.csv'), pd.read_csv(source/'trials.csv')
    source_config = OmegaConf.load(source/'config.yaml')
    duration = float(source_config.before_s + source_config.after_s)
    with np.load(source/'cache/cue_embeddings.npz') as cached:
        np.testing.assert_array_equal(cached['unit_ids'], units.id)
        np.testing.assert_array_equal(cached['trial_index'], trials.stored_trial_index)
        embedding, phase_counts = cached['embedding'], cached['phase_counts']
    active = phase_counts.sum(-1) > 0
    if embedding.shape[:2] != active.shape or active.shape != (len(trials), len(units)):
        raise ValueError('Embedding and trial metadata shapes do not agree')
    norm = np.linalg.norm(embedding, axis=-1, keepdims=True)
    if not np.isfinite(embedding[active]).all() or (norm[..., 0][active] <= 0).any():
        raise ValueError('Active trial embeddings must have finite, nonzero norm')
    embedding = np.divide(embedding, norm, out=np.zeros_like(embedding), where=norm > 0)
    condition = np.char.add(np.where(trials.animal_response.eq(0), 'Left · ', 'Right · '),
                           np.where(trials.rewarded.eq(1), 'Reward', 'Omission'))

    peak_trials = pd.read_csv(peak_source/'trials.csv')
    if peak_trials.trial_index.duplicated().any():
        raise ValueError('Peak response cache contains duplicate trial IDs')
    matched = pd.Index(peak_trials.trial_index).get_indexer(trials.stored_trial_index)
    if (matched < 0).any():
        raise ValueError('Some embedding trials are absent from the peak response cache')
    np.testing.assert_array_equal(peak_trials.condition.to_numpy()[matched],
                                  np.char.replace(np.char.lower(condition), ' · ', '_'))
    with np.load(peak_source/'cache/peak_timing.npz') as cached:
        np.testing.assert_array_equal(cached['unit_ids'], units.id)
        np.testing.assert_array_equal(cached['event_types'], ['onset', 'offset'])
        rates, offsets = cached['trial_rate_hz'][matched], cached['offsets_s']
    if rates.shape[:2] != active.shape or not np.isfinite(rates).all():
        raise ValueError('Invalid matched trial response cache')

    # Preserve the exact color ranges of the original December 10 display.
    original = pd.read_csv(source/'coordinates.csv', usecols=['recording_minute', 'firing_rate'])
    color_limits = {field: [float(original[field].min()), float(original[field].max())] for field in original}
    metadata = dict(population_units=len(units), eligible_trials=len(trials),
                    available_points=int(active.sum()))
    provenance = {**OmegaConf.to_container(cfg, resolve=True), **metadata,
                  'checkpoint': str(source_config.checkpoint),
                  'encoder_signature': str(source_config.encoder_signature),
                  'source_identity': str(source_config.source_identity), 'color_limits': color_limits,
                  'embedding_pooling': 'Mean of L2-normalized nonzero-spike trial vectors; mean L2-normalized.',
                  'response_pooling': 'Equal-weight mean of bout-aligned trial curves for the same contributing trials.',
                  'post_fraction': 'Total post-cue spikes / total cue-window spikes across contributing trials.'}
    OmegaConf.save(OmegaConf.create(provenance), output/'config.yaml')
    print(f'Pooling all {active.sum():,} active neuron–trial windows from {len(trials)} trials.', flush=True)
    for pooling in ['condition', 'session']:
        groups = ['Left · Reward', 'Right · Reward', 'Left · Omission', 'Right · Omission'] \
                 if pooling == 'condition' else ['All trials']
        records, vectors = [], []
        for group in groups:
            selected = condition == group if pooling == 'condition' else np.ones(len(trials), dtype=bool)
            for unit_row, unit in units.iterrows():
                contributing = np.flatnonzero(selected & active[:, unit_row])
                if not len(contributing):
                    continue
                mean = embedding[contributing, unit_row].mean(axis=0, dtype=np.float64)
                length = np.linalg.norm(mean)
                if not np.isfinite(length) or length <= 1e-12:
                    raise ValueError(f'Undefined pooled embedding for unit {unit.id}, {group}')
                vectors.append(mean/length)
                counts = phase_counts[contributing, unit_row].sum(axis=0, dtype=np.float64)
                response = rates[contributing, unit_row].mean(axis=0, dtype=np.float64)
                peaks, boundary = peak_timing(response, offsets)
                records.append(dict(unit_id=unit.id, condition=group, region=unit.ccf_acronym,
                    cell_label=unit.label, contributing_trials=len(contributing),
                    eligible_group_trials=int(selected.sum()),
                    recording_minute=trials.goCue_start_time.iloc[contributing].mean()/60,
                    firing_rate=counts.sum()/(len(contributing)*duration),
                    post_fraction=counts[1]/counts.sum(),
                    onset_peak_s=peaks[0], offset_peak_s=peaks[1],
                    onset_peak_boundary=boundary[0], offset_peak_boundary=boundary[1]))
        frame, vectors = pd.DataFrame(records), np.asarray(vectors, dtype=np.float32)
        print(f'{pooling}: {len(frame):,} points, {frame.unit_id.nunique()} units; fitting UMAP.', flush=True)
        mapper = UMAP(n_neighbors=int(cfg.neighbors), min_dist=float(cfg.min_dist), metric='cosine',
                      random_state=int(cfg.seed), n_jobs=1, n_epochs=int(cfg.umap_epochs))
        coordinates = mapper.fit_transform(vectors)
        if not np.isfinite(coordinates).all():
            raise ValueError('Nonfinite pooled UMAP coordinates')
        frame['umap_1'], frame['umap_2'] = coordinates.T
        frame.to_csv(output/f'{pooling}_coordinates.csv', index=False)
        np.savez_compressed(output/f'cache/{pooling}_embeddings.npz', embedding=vectors,
                            unit_ids=frame.unit_id.to_numpy(), condition=frame.condition.to_numpy(dtype=str))
        draw(frame, cfg, output, 'UMAP', None, metadata, cfg, pooling=pooling, color_limits=color_limits)
