"""Held-out alignment of population-state distances with forecasting swap harm."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.stats import spearmanr

from src.common.analysis import sha256
from src.data.io import require_compute
from src.experiments.forecasting.data import load_recordings, recording_identity
from src.models.population_forecast import PopulationForecastNuCLR
from src.training.population_geometry import symmetric_swap_harm, swap_ranking_loss


@torch.inference_mode()
def evaluate(model, data, starts, reference_ends, cfg):
    states, identities, targets = [], [], []
    for start in range(0, len(starts), cfg.batch_size):
        selected = starts[start:start + cfg.batch_size]
        ends = selected + data.context_bins
        states.append(model(data.windows(ends, cfg.device)).population_state)
        identities.append(model(data.windows(reference_ends[start:start + cfg.batch_size], cfg.device)).projection)
        targets.append(torch.as_tensor(np.stack([data.counts[:, end:end + data.future_bins] for end in ends]),
                                       dtype=torch.float32, device=cfg.device))
    state, identity, target = torch.cat(states), torch.cat(identities), torch.cat(targets)
    mask = torch.ones(target.shape[:2], dtype=torch.bool, device=cfg.device)
    harm = symmetric_swap_harm(model.forecaster, identity, state, target, mask, cfg.geometry.chunk_size)
    _, statistics = swap_ranking_loss(state, harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
    distances = (torch.cdist(state, state) / np.sqrt(state.shape[-1])).cpu().numpy()
    harm = harm.cpu().numpy()
    rank = [spearmanr(np.delete(distances[i], i), np.delete(harm[i], i)).statistic for i in range(len(starts))]
    off_diagonal = ~np.eye(len(starts), dtype=bool)
    statistics.update(windows=len(starts), mean_query_spearman=float(np.nanmean(rank)),
                      median_swap_harm=float(np.median(harm[off_diagonal])),
                      state_sd_mean=float(state.std(0).mean()),
                      median_state_distance=float(np.median(distances[off_diagonal])))
    return statistics, distances, harm


def run(run_directory, windows_per_session=80):
    require_compute()
    directory = Path(run_directory)
    cfg = OmegaConf.load(directory / 'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    output = directory / 'geometry_audit'
    output.mkdir(exist_ok=False)
    (output / 'cache').mkdir()
    records, _ = load_recordings(cfg)
    expected = recording_identity(records)
    checkpoints = {'forecast_only': Path(cfg.cohort_reference_checkpoint),
                   'forecast_geometry': directory / 'checkpoint.pt'}
    selections, support = {}, []
    for key, data in records.items():
        available = np.concatenate([np.arange(low, high - data.context_bins - data.future_bins + 1,
                                               data.context_bins + data.future_bins)
                                    for low, high in data.domains['test']])
        ids = np.linspace(0, len(available) - 1, min(windows_per_session, len(available))).astype(int)
        starts = available[ids]
        references = np.concatenate([np.linspace(low + data.context_bins, high, 8).astype(int)
                                     for low, high in data.domains['train']])
        reference_ends = []
        for i, start in enumerate(starts):
            earlier = references[references <= start]
            if not len(earlier):
                raise ValueError('No earlier training reference for held-out state')
            reference_ends.append(earlier[i % len(earlier)])
            support.append(dict(recording_id=key, context_start_s=data.origin + start * data.bin_size,
                                context_end_s=data.origin + (start + data.context_bins) * data.bin_size,
                                target_end_s=data.origin + (start + data.context_bins + data.future_bins) * data.bin_size,
                                reference_end_s=data.origin + reference_ends[-1] * data.bin_size))
        selections[key] = (starts, np.asarray(reference_ends))
    rows = []
    for label, checkpoint in checkpoints.items():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['recordings'] != expected:
            raise ValueError('Geometry comparison requires the same recorded units and sources')
        model = PopulationForecastNuCLR(**saved['config']['model']).to(cfg.device).eval()
        model.load_state_dict(saved['model'])
        for key, data in records.items():
            values, distance, harm = evaluate(model, data, *selections[key], cfg)
            rows.append(dict(model=label, session=data.info['session'][:10], recording_id=key, **values))
            np.savez_compressed(output / 'cache' / f'{label}_{key}.npz', distance=distance, swap_harm=harm)
            print(f'{label} · {data.info["session"][:10]}: rank={values["geometry_ranking_accuracy"]:.3f}, '
                  f'distance/harm Spearman={values["mean_query_spearman"]:.3f}', flush=True)
        del model, saved
    scores = pd.DataFrame(rows)
    scores.to_csv(output / 'scores.csv', index=False)
    pd.DataFrame(support).to_csv(output / 'windows.csv', index=False)
    OmegaConf.save(OmegaConf.create(dict(
        checkpoints={key: dict(path=str(path), sha256=sha256(path)) for key, path in checkpoints.items()},
        windows_per_session=windows_per_session, partition='test',
        geometry='Euclidean distance divided by sqrt(state dimension); signed symmetric future Poisson NLL increase under state substitution.',
        scope='Within-session comparisons on identical held-out windows and earlier training reference windows; all selected units.',
        interpretation='Online harm scores depend on each model decoder; alignment is evaluated separately for each model, not against biological ground truth.')),
        output / 'config.yaml')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, measure, title in zip(axes, ['mean_query_spearman', 'geometry_ranking_accuracy'],
                                  ['Distance vs. forecast substitution harm', 'Ordered donor pairs ranked correctly']):
        for session, group in scores.groupby('session'):
            ordered = group.set_index('model').loc[list(checkpoints)]
            ax.plot([0, 1], ordered[measure], 'o-', label=session)
        ax.set_xticks([0, 1], ['Forecast only', '+ Geometry'])
        ax.set_title(title)
        ax.set_ylabel('Mean within-query Spearman' if measure == 'mean_query_spearman' else 'Ranking accuracy')
        ax.axhline(0 if measure == 'mean_query_spearman' else .5, color='gray', ls='--', lw=1)
    axes[0].legend(fontsize=8)
    fig.suptitle('Geometry check · identical held-out windows · 80 per session')
    fig.savefig(output / 'held_out_geometry.png', dpi=180)
    plt.close(fig)
