"""Fixed-mask fitted-data diagnostics with static codes shared across all trials."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.training.pooled_geometry import geometry_losses
from src.experiments.reconstruction.pooled_plots import response_plots


def get_batch(record, rows, device, neurons=None):
    if neurons is None:
        neurons = torch.arange(len(record['units']))
    return (record['counts'][rows][:, neurons].to(device),
            record['baseline'][rows][:, neurons].to(device), record['scale'][neurons].to(device),
            record['events'][rows].to(device))


@torch.no_grad()
def pooled_features(model, record, masks, cfg):
    model.eval()
    total = torch.zeros((len(record['units']), model.backbone.dim), device=cfg.device, dtype=torch.float64)
    for start in range(0, len(record['trials']), cfg.evaluation_batch_size):
        rows = slice(start, start + cfg.evaluation_batch_size)
        values = get_batch(record, rows, cfg.device)
        with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
            _, windows = model.encode(*values, masks[rows].to(cfg.device), cfg.data.bin_size_s)
        total += windows.double().sum(0)
    return (total / len(record['trials'])).float()


def ratio_score(error, reference):
    return np.divide(error, reference, out=np.full_like(error, np.nan), where=reference > 1e-10)


@torch.inference_mode()
def evaluate(model, records, cfg, output, epoch, make_plots=True, static_identities=None):
    model.eval()
    sessions, unit_tables, geometry = [], [], []
    epoch_dir = output / 'epochs' / f'epoch_{epoch:02d}'
    epoch_dir.mkdir(parents=True, exist_ok=True)
    for index, (key, record) in enumerate(records.items()):
        masks = record['diagnostic_mask']
        if static_identities is None:
            pool = pooled_features(model, record, masks, cfg)
            identity = model.static_codes(pool)
        else:
            identity = static_identities[key]
        all_states, predictions = [], []
        for start in range(0, len(masks), cfg.evaluation_batch_size):
            rows = slice(start, start + cfg.evaluation_batch_size)
            values = get_batch(record, rows, cfg.device)
            with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                tokens, _ = model.encode(*values, masks[rows].to(cfg.device), cfg.data.bin_size_s)
                states = model.trial_codes(tokens, identity)
                prediction = model.predict(identity, states)
            predictions.append(prediction.float().cpu().numpy())
            all_states.append(states.float())
        predicted, states = np.concatenate(predictions), torch.cat(all_states)
        target, mask = record['targets'].numpy(), masks.numpy()
        error = ((target - predicted) ** 2 * mask).sum((0, 2))
        denominator = ((target - record.get('reference_mean', target.mean(0))) ** 2 * mask).sum((0, 2))
        centered, pred_centered = target - target.mean(-1, keepdims=True), predicted - predicted.mean(-1, keepdims=True)
        shape_error = ((centered - pred_centered) ** 2 * mask).sum((0, 2))
        shape_reference = ((centered - record.get('reference_shape_mean', centered.mean(0))) ** 2 * mask).sum((0, 2))
        observed_rates, predicted_rates = target.mean(-1), predicted.mean(-1)
        rate_error = ((observed_rates - predicted_rates) ** 2).sum(0)
        rate_reference = ((observed_rates - record.get('reference_rate_mean', observed_rates.mean(0))) ** 2).sum(0)
        unit = pd.DataFrame(dict(session=key, unit_id=record['units'].id,
            masked_mse=error / mask.sum((0, 2)), trial_variation_r2=1 - ratio_score(error, denominator),
            temporal_shape_r2=1 - ratio_score(shape_error, shape_reference),
            trial_rate_r2=1 - ratio_score(rate_error, rate_reference)))
        trial_counts = record['counts'].sum(-1).numpy()
        concentrated = np.sort(trial_counts, axis=0)[-int(np.ceil(len(trial_counts) * .1)):].sum(0)
        concentration = record.get('top10_trial_spike_fraction', ratio_score(concentrated, trial_counts.sum(0)))
        rare = record.get('infrequent_response_group', concentration >= np.nanquantile(concentration, .75))
        unit['top10_trial_spike_fraction'] = concentration
        unit['infrequent_response_group'] = rare
        unit_tables.append(unit)
        variants = {'trial_shuffled': [], 'neuron_shuffled': [], 'trial_mean': []}
        shuffled = torch.roll(torch.arange(len(states), device=cfg.device), len(states) // 2)
        unit_order = torch.randperm(len(identity), generator=torch.Generator().manual_seed(cfg.seed + index)).to(cfg.device)
        mean = states.mean(0, keepdim=True)
        for start in range(0, len(states), cfg.evaluation_batch_size):
            rows = slice(start, start + cfg.evaluation_batch_size)
            with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                values = dict(trial_shuffled=model.predict(identity, states[shuffled[rows]]),
                              neuron_shuffled=model.predict(identity[unit_order], states[rows]),
                              trial_mean=model.predict(identity, mean.expand(len(states[rows]), -1)))
            for name, value in values.items():
                variants[name].append(value.float().cpu().numpy())
        mean_error = float(np.mean(unit.masked_mse))
        row = dict(session=key, epoch=epoch, diagnostic_mse=mean_error,
                   trial_variation_r2=float(np.nanmedian(unit.trial_variation_r2)),
                   temporal_shape_r2=float(np.nanmedian(unit.temporal_shape_r2)),
                   trial_rate_r2=float(np.nanmedian(unit.trial_rate_r2)))
        row['infrequent_trial_variation_r2'] = float(np.nanmedian(unit.loc[rare, 'trial_variation_r2']))
        row['other_trial_variation_r2'] = float(np.nanmedian(unit.loc[~rare, 'trial_variation_r2']))
        for name, arrays in variants.items():
            other = np.concatenate(arrays)
            mse = np.mean(((other - target) ** 2 * mask).sum((0, 2)) / mask.sum((0, 2)))
            row[name.replace('shuffled', 'shuffle') + '_cost'] = float(mse - mean_error)
        rng = np.random.default_rng(cfg.seed + index)
        chosen = torch.as_tensor(np.sort(rng.choice(len(states), min(cfg.evaluation.geometry_trials, len(states)), replace=False)))
        neurons = torch.as_tensor(np.sort(rng.choice(len(identity), min(cfg.evaluation.geometry_neurons, len(identity)), replace=False)), device=cfg.device)
        with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
            _, _, ts, ns, th, nh = geometry_losses(model, identity, states[chosen.to(cfg.device)],
                record['targets'][chosen].to(cfg.device), masks[chosen].to(cfg.device), neurons,
                record['weights'][chosen].to(cfg.device), cfg.geometry)
        for name, stats, codes, harm in [('trial', ts, states[chosen.to(cfg.device)], th),
                                         ('neuron', ns, identity[neurons], nh)]:
            distance = torch.cdist(codes.float(), codes.float()).cpu().numpy()
            upper = np.triu_indices(len(codes), 1)
            values = harm.cpu().numpy()[upper]
            rho = float(spearmanr(distance[upper], values).statistic) if np.std(values) > 1e-12 else np.nan
            row[name + '_geometry_accuracy'] = stats['geometry_ranking_accuracy'] if stats['geometry_triplets'] else np.nan
            geometry.append(dict(session=key, epoch=epoch, space=name, distance_harm_spearman=rho,
                                 triplets=stats['geometry_triplets'], ranking_accuracy=row[name + '_geometry_accuracy']))
            if 'geometry_repulsion_loss' in stats:
                for metric in ('ranking_loss', 'repulsion_loss', 'repulsion_pairs', 'repulsion_active_pairs'):
                    value = stats[f'geometry_{metric}']
                    row[f'{name}_diagnostic_geometry_{metric}'] = value
                    geometry[-1][metric] = value
        sessions.append(row)
        if make_plots:
            response_plots(cfg, key, record, predicted, epoch, output)
        np.savez_compressed(epoch_dir / f'{key}_embeddings.npz', static_embeddings=identity.float().cpu().numpy(),
                            trial_latents=states.cpu().numpy())
        if epoch == cfg.epochs:
            np.save(output / 'cache' / f'{key}_diagnostic_reconstruction.npy', predicted)
        print(f'Epoch {epoch} diagnostic {key}: masked MSE={mean_error:.4f}; '
              f'trial-variation R²={row["trial_variation_r2"]:.4f}; '
              f'trial shuffle cost={row["trial_shuffle_cost"]:.4f}', flush=True)
    session_table = pd.DataFrame(sessions)
    session_table.to_csv(epoch_dir / 'session_metrics.csv', index=False)
    pd.concat(unit_tables, ignore_index=True).to_csv(epoch_dir / 'unit_metrics.csv', index=False)
    pd.DataFrame(geometry).to_csv(epoch_dir / 'geometry_metrics.csv', index=False)
    return session_table.drop(columns=['session', 'epoch']).mean().to_dict()
