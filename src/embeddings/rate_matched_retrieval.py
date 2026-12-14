"""Compare frozen encoders on identical window pairs and similar-rate distractors."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_model
from src.data.dataset import BrainsetsDataset
from src.training.sampling import pair_indices, sample_pair


def retrieval_accuracy(scores, candidates):
    """Bidirectional top-one accuracy, with fractional credit for exact ties."""
    correct = []
    for values in [scores, scores.T]:
        values = np.where(candidates, values, -np.inf)
        winners = values == values.max(axis=1, keepdims=True)
        correct.append(np.diag(winners)/winners.sum(1))
    return np.mean(correct, axis=0)


@torch.inference_mode()
def run(baseline_checkpoint, matched_checkpoint, output, pairs_per_recording=12):
    output = Path(output)
    baseline, old_config, old_saved = load_model(baseline_checkpoint, 'cuda')
    matched, new_config, new_saved = load_model(matched_checkpoint, 'cuda')
    if old_saved['epoch'] != 10 or new_saved['epoch'] != 10:
        raise ValueError('Expected two ten-epoch checkpoints')
    for key in ['data', 'sampling', 'model']:
        if old_config[key] != new_config[key]:
            raise ValueError(f'Encoders differ in {key}')
    if baseline.rate_compression_power or matched.rate_compression_power:
        raise ValueError('This comparison requires original inputs for both models')
    if old_saved['data_fingerprint'] != new_saved['data_fingerprint']:
        raise ValueError('Checkpoint datasets differ')
    if pairs_per_recording < 1:
        raise ValueError('Need a positive number of evaluation pairs')
    torch.set_num_threads(4)
    cfg = OmegaConf.create(old_config)
    dataset = BrainsetsDataset(cfg.data, cfg.get('cohort'))
    if dataset.fingerprint != old_saved['data_fingerprint']:
        raise ValueError('Current data differ from training')
    bandwidth = float(new_config['loss']['negative_rate_bandwidth'])
    min_rate = float(new_config['loss']['negative_rate_min_hz'])
    models = {'Original': baseline, 'Rate-matched': matched}
    rows, pair_rows = [], []
    for key in dataset.keys():
        view = dataset.load_session(*key)
        try:
            if str(view.session).startswith('2025-04-08'):
                continue
            indices = pair_indices({key: view}, [key], np.random.default_rng(20261107), cfg.sampling,
                                   random_offset=False, min_distance=float(cfg.sampling.duration))
            chosen = np.unique(np.linspace(0, len(indices)-1, min(pairs_per_recording, len(indices))).astype(int))
            if not len(chosen):
                raise ValueError(f'No non-overlapping pairs for {key}')
            rates = view.firing_rates_hz
            log_rates = np.log2(np.maximum(rates, min_rate))
            candidates = abs(log_rates[:, None]-log_rates[None, :]) <= bandwidth
            all_candidates = np.ones_like(candidates)
            eligible = candidates.sum(1) >= 3
            scores = {name: [] for name in [*models, 'Window rate only']}
            for index in np.array(indices, dtype=object)[chosen]:
                sample = sample_pair(view, index, cfg.sampling, unit_dropout=False)
                if abs(index.start_a-index.start_b) < cfg.sampling.duration-1e-8:
                    raise ValueError('Evaluation windows overlap')
                counts = np.stack([sample.window_a, sample.window_b])
                tensor = torch.from_numpy(counts).to('cuda')
                pair_rows.append(dict(recording_id=view.recording.path.stem, start_a=index.start_a,
                                      start_b=index.start_b, duration_s=cfg.sampling.duration))
                for name, model in models.items():
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        projection = model(tensor).projection.float().cpu().numpy()
                    norms = np.linalg.norm(projection, axis=-1, keepdims=True)
                    if not np.isfinite(projection).all() or not (norms > 0).all():
                        raise ValueError('Invalid contrastive projections during retrieval evaluation')
                    projection /= norms
                    similarity = projection[0] @ projection[1].T
                    scores[name].append(np.stack([retrieval_accuracy(similarity, all_candidates),
                                                 retrieval_accuracy(similarity, candidates)]))
                window_rates = counts.sum(-1)/cfg.sampling.duration
                window_log = np.log2(np.maximum(window_rates, min_rate))
                similarity = -abs(window_log[0, :, None]-window_log[1, None, :])
                scores['Window rate only'].append(np.stack([retrieval_accuracy(similarity, all_candidates),
                                                           retrieval_accuracy(similarity, candidates)]))
            for name, observed in scores.items():
                accuracy = np.mean(observed, axis=0)
                table = view.units[['source_unit_row', 'id', 'animal', 'session', 'label']].copy()
                table['recording_id'] = view.recording.path.stem
                table['model'] = name
                table['recording_rate_hz'] = rates
                table['pairs'] = len(chosen)
                table['all_accuracy'] = accuracy[0]
                table['all_chance'] = 1/view.n_units
                table['matched_candidates'] = candidates.sum(1)
                table['matched_eligible'] = eligible
                table['matched_accuracy'] = np.where(eligible, accuracy[1], np.nan)
                table['matched_chance'] = np.where(eligible, 1/candidates.sum(1), np.nan)
                rows.append(table)
            print(f'Evaluated {view.recording.path.stem}: {len(chosen)} pairs, {eligible.sum()}/{view.n_units} units have ≥2 similar-rate negatives.', flush=True)
        finally:
            view.close()
    table = pd.concat(rows, ignore_index=True)
    summary = table.groupby('model', sort=False).agg(
        neurons=('id', 'size'), matched_neurons=('matched_eligible', 'sum'),
        all_accuracy=('all_accuracy', 'mean'), all_chance=('all_chance', 'mean'),
        matched_accuracy=('matched_accuracy', 'mean'), matched_chance=('matched_chance', 'mean')).reset_index()
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output/'unit_retrieval.csv', index=False)
    pd.DataFrame(pair_rows).to_csv(output/'window_pairs.csv', index=False)
    summary.to_csv(output/'retrieval_summary.csv', index=False)
    plot(summary, output, bandwidth, pairs_per_recording)
    print(summary.to_string(index=False), flush=True)


def plot(summary, output, bandwidth, pairs_per_recording):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, mode, title in zip(axes, ['all', 'matched'], ['All other neurons', 'Similar-rate distractors']):
        values = summary[f'{mode}_accuracy'].to_numpy()*100
        ax.bar(np.arange(len(summary)), values, color=['#365C99', '#27877E', '#9EA5AE'])
        ax.axhline(summary[f'{mode}_chance'].iloc[0]*100, color='#667788', linestyle='--', label='Mean chance')
        for x, value in enumerate(values):
            ax.text(x, value+1, f'{value:.1f}%', ha='center')
        ax.set(title=title, xticks=np.arange(len(summary)), xticklabels=['Original', 'Rate-matched', 'Rate alone'],
               ylabel='Neuron matching accuracy (%)', ylim=(0, 100))
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle('Matched-window retrieval · frozen ten-epoch nuCLR models', fontsize=17, weight='bold')
    fig.text(.06, .025,
             f'{pairs_per_recording} identical non-overlapping 20 s pairs per recording, both directions; dropout off. Each neuron receives equal weight.\n'
             f'Similar-rate pool: |Δ log2 Hz| ≤ {bandwidth:g}, with at least two negatives; rates estimated over eligible recording intervals.\n'
             'Rate alone matches observed window rates. Exact ties receive fractional credit. Training recordings; this is not held-out-session generalization.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.07, right=.98, top=.85, bottom=.24, wspace=.25)
    fig.savefig(output/'rate_matched_retrieval.png', dpi=180, facecolor='white')
    plt.close(fig)
