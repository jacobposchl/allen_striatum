"""Summarize the random-initialization selective-neighbor experiment."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from sklearn.metrics import pairwise_distances
from umap import UMAP

from src.experiments.reconstruction.shared_latent_maps import plot_metadata
from src.experiments.reconstruction.pooled_data import load_cached, response_masks
from src.experiments.reconstruction.pooled_evaluate import get_batch
from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction
from src.training.selective_neighbors import rate_matched_candidates, prediction_errors, evidence_gates
from src.experiments.reconstruction.selective_neighbors import calibration_rows


def load_latents(source, epoch):
    neurons, trials, neuron_values, trial_values = [], [], [], []
    for item in pd.read_csv(source/'recordings.csv').itertuples():
        units = pd.read_csv(source/'recordings'/item.session/'units.csv')
        table = pd.read_csv(source/'recordings'/item.session/'trials.csv')
        contexts = np.load(source/'cache'/'identity_contexts'/f'{item.session}.npy', mmap_mode='r')
        rates = contexts.sum(axis=(0, 2), dtype=np.float64)/(len(contexts)*20.)
        neurons.append(pd.DataFrame(dict(session=item.session, animal=str(item.recording_id.split('_')[0]),
            unit_id=units.id, source_unit_row=units.source_unit_row, region=units.ccf_acronym,
            cell_type=units.label.where(units.label.isin(['D1', 'D2']), 'Untagged'), firing_rate_hz=rates)))
        with np.load(source/'cache'/f'{item.session}.npz') as counts:
            rate = counts['counts'].sum(axis=(1, 2))/(len(units)*3.5)
        trials.append(pd.DataFrame(dict(session=item.session, animal=str(item.recording_id.split('_')[0]),
            trial_row=np.arange(len(table)), outcome=np.where(table.rewarded.eq(1), 'Reward', 'Omission'),
            choice=np.where(table.animal_response.eq(0), 'Left', 'Right'), population_rate_hz=rate)))
        with np.load(source/'epochs'/f'epoch_{epoch:02d}'/f'{item.session}_embeddings.npz') as saved:
            neuron_values.append(saved['static_embeddings']); trial_values.append(saved['trial_latents'])
    return pd.concat(neurons, ignore_index=True), np.concatenate(neuron_values), \
        pd.concat(trials, ignore_index=True), np.concatenate(trial_values)


@torch.no_grad()
def audit_focus(source, cfg, neuron_frame, neuron_values):
    saved = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    model = FrozenIdentityReconstruction(cfg.backbone, **OmegaConf.to_container(cfg.model)).to(cfg.device).eval()
    model.load_state_dict(saved['model'])
    records = load_cached(cfg, source)
    all_codes = torch.from_numpy(neuron_values).to(cfg.device)
    sessions = neuron_frame.session.to_numpy()
    rates = np.concatenate([r['units'].firing_rate.to_numpy(float) for r in records.values()])
    tables = []
    for index, (key, record) in enumerate(records.items()):
        codes = all_codes[sessions == key]
        candidates, valid = rate_matched_candidates(codes, all_codes, rates[sessions == key], rates,
            sessions, key, cfg.neighbors.nearest, cfg.selective.max_rate_ratio)
        donors = all_codes[torch.as_tensor(candidates, device=cfg.device)]
        mask = response_masks(record['targets'].shape, cfg.masking.fraction, cfg.masking.block_bins, cfg.seed+70000+index)
        focus_total = np.zeros(len(codes)); share_total = np.zeros(len(codes))
        rng = np.random.default_rng(cfg.seed+80000+index)
        for repeat in range(4):
            rows = calibration_rows(record, torch.tensor([], dtype=torch.long),
                cfg.selective.calibration_trials, rng, 3.5)
            hidden = mask[rows].to(cfg.device); target = record['targets'][rows].to(cfg.device)
            with torch.autocast(cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                _, states = model(*get_batch(record, rows, cfg.device), hidden, codes, cfg.data.bin_size_s)
                own = prediction_errors(model, codes[:, None], states, target, hidden).squeeze(-1)
                donor = prediction_errors(model, donors, states, target, hidden)
            zero = (target.square()*hidden).sum(-1)/hidden.sum(-1).clamp_min(1)
            focus, share, _ = evidence_gates(own, donor, zero, valid, cfg.selective)
            focus_total += focus.cpu().numpy()/4
            share_total += share.float().mean(1).cpu().numpy()/4
        table = neuron_frame.loc[sessions == key].copy()
        table['focus_weight'] = focus_total; table['sharing_fraction'] = share_total
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def run(source):
    source = Path(source); cfg = OmegaConf.load(source/'config.yaml')
    saved = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    if saved['smoke'] or saved['epoch'] != cfg.epochs:
        raise ValueError('A completed production run is required')
    torch.set_num_threads(cfg.cpu_threads)
    torch.backends.mha.set_fastpath_enabled(False)
    output = source/'selective_analysis'; output.mkdir(exist_ok=False)
    neurons, values, trials, states = load_latents(source, cfg.epochs)
    for name, frame, features in [('neuron', neurons, values), ('trial', trials, states)]:
        xy = UMAP(n_neighbors=30, min_dist=.15, metric='cosine', n_epochs=300,
                  random_state=17, n_jobs=1).fit_transform(features)
        frame['umap_1'], frame['umap_2'] = xy.T
        frame.to_csv(output/f'{name}_umap_coordinates.csv', index=False)
        options = {} if name == 'neuron' else dict(categories=[('animal', 'Animal'),
            ('session', 'Session'), ('outcome', 'Outcome')], rate_field='population_rate_hz')
        plot_metadata(frame, output/f'{name}_umap.png',
            f'{name.title()} latents · selective reconstruction from random weights · {cfg.epochs} epochs',
            'Both encoders initialized randomly. Original latent features; metadata only colors the points.\n'
            'Familiar-trial diagnostics and full-session neuron context; no held-out performance claim.',
            'Neuron firing rate' if name == 'neuron' else 'Population firing rate', 17, **options)
    audit = audit_focus(source, cfg, neurons, values)
    audit.to_csv(output/'final_focus_audit.csv', index=False)
    history = pd.read_csv(source/'training_history.csv')
    geometry = pd.read_csv(source/'neuron_geometry_history.csv')
    # Use the same full-context firing rate as the UMAP and earlier geometry analyses.
    geometry['recorded_rate_knn10_spearman'] = geometry.rate_knn10_spearman
    for row in geometry.itertuples():
        arrays = []
        for key in neurons.session.unique():
            with np.load(source/'epochs'/f'epoch_{row.epoch:02d}'/f'{key}_embeddings.npz') as saved_latents:
                arrays.append(saved_latents['static_embeddings'])
        distance = pairwise_distances(np.concatenate(arrays).astype(np.float64), metric='cosine')
        np.fill_diagonal(distance, np.inf)
        radius = np.partition(distance, 9, axis=1)[:, :10].mean(1)
        geometry.loc[row.Index, 'rate_knn10_spearman'] = spearmanr(neurons.firing_rate_hz, radius).statistic
    geometry.to_csv(output/'neuron_geometry_history.csv', index=False)
    labels = pd.read_csv(source/'neighbor_label_agreement.csv')
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    diagnostic = history.dropna(subset=['diagnostic_mse'])
    axes[0, 0].plot(diagnostic.epoch, diagnostic.diagnostic_mse, 'o-', color='#2378B5')
    axes[0, 0].set(title='Fixed-mask reconstruction', xlabel='Epoch', ylabel='Normalized MSE')
    for field, color in [('session', '#2378B5'), ('animal', '#82559C')]:
        rows = labels[labels.grouping.eq(field)]
        axes[0, 1].plot(rows.epoch, 100*rows.agreement, 'o-', label='Trial '+field, color=color)
        axes[0, 1].plot(geometry.epoch, 100*geometry['neuron_same_'+field], 's--', label='Neuron '+field, color=color)
    axes[0, 1].set(title='Original-space cosine 15NN', xlabel='Epoch', ylabel='Same-label neighbors (%)', ylim=(0, 100))
    axes[0, 1].legend(frameon=False)
    axes[0, 2].plot(geometry.epoch, geometry.rate_knn10_spearman, 'o-', color='#319A78')
    axes[0, 2].set(title='Firing rate vs. neuron 10NN distance', xlabel='Epoch', ylabel='Spearman correlation', ylim=(-1, 1))
    axes[1, 0].plot(history.epoch, 100*history.focus_fraction, label='Neurons earning focus')
    axes[1, 0].plot(history.epoch, 100*history.sharing_fraction, label='Pairs accepted for sharing')
    axes[1, 0].set(title='Selective gates during training', xlabel='Epoch', ylabel='Accepted (%)')
    axes[1, 0].legend(frameon=False)
    groups = pd.qcut(audit.firing_rate_hz, 5, labels=False)
    grouped = audit.groupby(groups).agg(rate=('firing_rate_hz', 'median'), focus=('focus_weight', 'mean'), sharing=('sharing_fraction', 'mean'))
    grouped.to_csv(output/'focus_by_rate_quintile.csv', index_label='rate_quintile')
    axes[1, 1].plot(grouped.rate, grouped.focus, 'o-', label='Extra focus weight')
    axes[1, 1].plot(grouped.rate, grouped.sharing, 's-', label='Accepted sharing fraction')
    axes[1, 1].set(title='Final gates by firing rate', xlabel='Rate-quintile median (Hz)', ylabel='Mean weight / fraction', xscale='log')
    axes[1, 1].legend(frameon=False)
    axes[1, 2].plot(geometry.epoch, geometry.effective_rank, 'o-', color='#B36332')
    axes[1, 2].set(title='Neuron latent effective rank', xlabel='Epoch', ylabel='Entropy-based effective rank')
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False); ax.grid(alpha=.15)
    fig.suptitle('Selective-neighbor reconstruction · both encoders trained from random weights', fontsize=18)
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.text(.04, .015, 'Gate thresholds are heuristic. Final gate audit uses four new calibration draws from fitted trials; no independent test set.', fontsize=10)
    fig.savefig(output/'training_and_geometry.png', dpi=180); plt.close(fig)
    reconstruction = []
    for epoch in [0, int(cfg.epochs)]:
        units = pd.read_csv(source/'epochs'/f'epoch_{epoch:02d}'/'unit_metrics.csv')
        units = units.merge(neurons[['session', 'unit_id', 'firing_rate_hz']],
                            on=['session', 'unit_id'], validate='one_to_one')
        units['rate_quintile'] = pd.qcut(units.firing_rate_hz, 5, labels=False)
        summary = units.groupby('rate_quintile').agg(rate_hz=('firing_rate_hz', 'median'),
            neurons=('unit_id', 'size'), mean_masked_mse=('masked_mse', 'mean'),
            median_trial_r2=('trial_variation_r2', 'median')).reset_index()
        summary['epoch'] = epoch
        reconstruction.append(summary)
    reconstruction = pd.concat(reconstruction, ignore_index=True)
    reconstruction.to_csv(output/'reconstruction_by_rate_quintile.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for epoch, group in reconstruction.groupby('epoch', sort=False):
        axes[0].plot(group.rate_hz, group.mean_masked_mse, 'o-', label=f'Epoch {epoch}')
        axes[1].plot(group.rate_hz, group.median_trial_r2, 'o-', label=f'Epoch {epoch}')
    for ax, title, ylabel in zip(axes, ['Masked reconstruction', 'Trial-to-trial variation'],
                                ['Mean normalized MSE', 'Median neuron R²']):
        ax.set(title=title, xlabel='Rate-quintile median (Hz)', ylabel=ylabel, xscale='log')
        ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False); ax.grid(alpha=.15)
    axes[1].axhline(0, color='#999999', lw=.8)
    fig.suptitle('Reconstruction by firing rate · identical neurons and diagnostic masks')
    fig.tight_layout(); fig.savefig(output/'reconstruction_by_rate.png', dpi=180); plt.close(fig)
    print(geometry.iloc[[0, -1]].to_string(index=False))
    print(grouped.to_string())
    print(f'Completed: {output}', flush=True)
