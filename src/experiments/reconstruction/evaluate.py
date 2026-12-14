"""Descriptive reconstruction and state-geometry diagnostics on the fitted trials."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.experiments.reconstruction.data import batch_trials
from src.models.population_forecast import poisson_nll
from src.training.population_geometry import symmetric_swap_harm, swap_ranking_loss


@torch.inference_mode()
def evaluate(cfg, records, table, model, output, history):
    model.eval()
    state_array = np.empty((len(table), cfg.model.state_dim), np.float32)
    rows, geometry_rows = [], []
    rng = np.random.default_rng(cfg.seed)
    for key, record in records.items():
        indices = np.flatnonzero(table.recording_id.eq(key))
        states, rates = [], []
        for start in range(0, len(indices), cfg.batch_size):
            ids = indices[start:start + cfg.batch_size]
            counts, identity, mask = batch_trials(records, table, ids, cfg.device)
            state, prediction = model(counts, identity, mask)
            states.append(state)
            rates.append(prediction.cpu().numpy())
        states = torch.cat(states)
        rates = np.concatenate(rates)
        state_array[indices] = states.cpu().numpy()
        target = torch.as_tensor(record['counts'].astype(np.float32), device=cfg.device)
        identity = record['identities'].to(cfg.device)
        shifted = torch.roll(states, max(1, len(states) // 2), dims=0)
        shifted_rates = torch.cat([model.decode(identity[None].expand(len(s), -1, -1),
                                                s[:, None].expand(-1, len(identity), -1))
                                   for s in shifted.split(cfg.batch_size)])
        predicted = torch.as_tensor(rates, device=cfg.device)
        average_state = states.mean(0)[None, None].expand(1, len(identity), -1)
        mean_state_rates = model.decode(identity[None], average_state).expand_as(target)
        psth = target.mean(0, keepdim=True).clamp_min(1e-6).expand_as(target)
        constant = target.mean((0, 2), keepdim=True).clamp_min(1e-6).expand_as(target)
        scores = {}
        for name, prediction in [('reconstruction', predicted), ('swapped_state', shifted_rates),
                                 ('mean_state', mean_state_rates), ('unit_psth', psth), ('unit_mean', constant)]:
            scores[name] = poisson_nll(prediction, target).mean((1, 2)).cpu().numpy()
        for local, index in enumerate(indices):
            row = dict(recording_id=key, trial_row=int(table.trial_row.iloc[index]),
                       stored_trial_index=int(table.stored_trial_index.iloc[index]))
            row.update({name + '_nll': float(values[local]) for name, values in scores.items()})
            rows.append(row)
        np.save(output / 'cache' / f'{key}_reconstructed_counts.npy', rates)
        chosen = np.sort(rng.choice(len(indices), min(cfg.evaluation.geometry_trials_per_session, len(indices)), replace=False))
        selected_state = states[chosen]
        selected_targets = target[chosen]
        selected_identity = identity[None].expand(len(chosen), -1, -1)
        selected_mask = torch.ones(selected_targets.shape[:2], dtype=torch.bool, device=cfg.device)
        harm = symmetric_swap_harm(model.decode, selected_identity, selected_state, selected_targets,
                                   selected_mask, cfg.geometry.chunk_size)
        _, stats = swap_ranking_loss(selected_state, harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
        distance = torch.cdist(selected_state, selected_state) / np.sqrt(cfg.model.state_dim)
        d, h = distance.cpu().numpy(), harm.cpu().numpy()
        upper = np.triu_indices(len(chosen), 1)
        np.fill_diagonal(d, np.inf)
        neighbor = np.argsort(d, axis=1)[:, :5]
        far = np.argsort(d, axis=1)[:, -6:-1]
        geometry_rows.append(dict(recording_id=key, trials=len(indices), geometry_trials=len(chosen),
                                  distance_harm_spearman=float(spearmanr(d[upper], h[upper]).statistic),
                                  geometry_ranking_accuracy=stats['geometry_ranking_accuracy'],
                                  geometry_triplets=stats['geometry_triplets'],
                                  nearest5_harm=float(h[np.arange(len(chosen))[:, None], neighbor].mean()),
                                  farthest5_harm=float(h[np.arange(len(chosen))[:, None], far].mean()),
                                  state_dimension_std=float(states.std(0).mean())))
        np.fill_diagonal(d, 0)
        np.savez_compressed(output / 'cache' / f'{key}_geometry.npz', trial_rows=chosen, distance=d, swap_harm=h)
        print(f'Evaluation {key}: own NLL={scores["reconstruction"].mean():.4f}, '
              f'swapped={scores["swapped_state"].mean():.4f}, '
              f'geometry rank={stats["geometry_ranking_accuracy"]:.3f}', flush=True)
        del target, predicted, shifted_rates, psth, constant, mean_state_rates
    np.save(output / 'dynamic_latents.npy', state_array)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / 'reconstruction_scores.csv', index=False)
    metrics.groupby('recording_id').mean(numeric_only=True).drop(columns=['trial_row', 'stored_trial_index']).to_csv(output / 'reconstruction_summary.csv')
    geometry = pd.DataFrame(geometry_rows)
    geometry.to_csv(output / 'geometry_summary.csv', index=False)
    plot(cfg, records, output, history, metrics, geometry)


def plot(cfg, records, output, history, metrics, geometry):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(history.epoch, history.reconstruction_nll, 'o-', color='#447c9c')
    axes[0, 0].set(xlabel='Epoch', ylabel='Poisson NLL / unit / bin', title='Trial reconstruction')
    active = history.geometry_active
    axes[0, 1].plot(history.loc[active, 'epoch'], history.loc[active, 'geometry_loss'], 'o-', color='#8a5ba1')
    axes[0, 1].set(xlabel='Epoch', ylabel='Ranking loss', title='Geometry auxiliary active in epochs 2–10')
    axes[1, 0].plot(history.loc[active, 'epoch'], history.loc[active, 'geometry_ranking_accuracy'], 'o-', color='#389a80')
    axes[1, 0].axhline(.5, color='gray', ls='--')
    axes[1, 0].set(xlabel='Epoch', ylabel='Swap-cost ordering agreement', ylim=(0, 1), title='Minibatch geometry alignment')
    summary = metrics.groupby('recording_id').mean(numeric_only=True)
    for i, (key, row) in enumerate(summary.iterrows()):
        names = ['unit_mean', 'unit_psth', 'mean_state', 'reconstruction', 'swapped_state']
        axes[1, 1].plot(range(len(names)), [row[name + '_nll'] for name in names], 'o-', label=key[7:17])
    axes[1, 1].set_xticks(range(5), ['Unit mean', 'Unit PSTH', 'Mean state', 'Own state', 'Swapped state'], rotation=15)
    axes[1, 1].set(ylabel='Poisson NLL / unit / bin', title='Same-data reconstruction comparison')
    axes[1, 1].legend(frameon=False)
    fig.suptitle('Fixed session neuron identities + trial reconstruction + population geometry', fontsize=14)
    fig.text(.06, .015, 'Cue −1 to +1 s; 20-ms count bins; 32D population state. All eligible trials used for fitting.\n'
             'Identity vectors frozen. Geometry targets detached. Comparisons are descriptive, not held-out prediction.', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(output / 'training_and_reconstruction.png', dpi=180)
    plt.close(fig)

    key = next(iter(records))
    record = records[key]
    rates = np.load(output / 'cache' / f'{key}_reconstructed_counts.npy') / cfg.bin_size_s
    observed = record['counts'].astype(float) / cfg.bin_size_s
    # Display units with the largest trial-dependent change in their reconstructed time courses.
    centered = rates - rates.mean(-1, keepdims=True)
    selected = np.argsort(centered.var(0).mean(-1))[-3:][::-1]
    shown = np.linspace(0, len(rates) - 1, 30).round().astype(int)
    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(2, 6, width_ratios=[1, .045, 1, .045, 1, .045],
                            left=.06, right=.95, bottom=.13, top=.85, hspace=.35, wspace=.48)
    axes = np.array([[fig.add_subplot(grid[row, 2 * col]) for col in range(3)] for row in range(2)])
    for col, unit in enumerate(selected):
        actual = gaussian_filter1d(observed[shown, unit], 2.5, axis=-1)
        prediction = gaussian_filter1d(rates[shown, unit], 2.5, axis=-1)
        high = max(actual.max(), prediction.max())
        for row, values in enumerate([actual, prediction]):
            image = axes[row, col].imshow(values, aspect='auto', origin='lower', interpolation='nearest',
                                          extent=(-cfg.seconds_each_side, cfg.seconds_each_side, -.5, len(shown) - .5),
                                          cmap='magma', vmin=0, vmax=high)
            axes[row, col].axvline(0, color='white', lw=.8, ls='--')
            axes[row, col].set(xlabel='Time from cue (s)')
            if col == 0:
                axes[row, col].set_ylabel('Chronologically sampled trial')
        info = record['units'].iloc[unit]
        axes[0, col].set_title(f'Unit {info.id} · {info.ccf_acronym} {info.decoder_label.upper()}\nObserved')
        axes[1, col].set_title('Reconstructed')
        fig.colorbar(image, cax=fig.add_subplot(grid[:, 2 * col + 1]), label='Hz')
    fig.suptitle(f'{key[7:17]} · Example observed and reconstructed temporal activity', fontsize=15)
    fig.text(.07, .02, 'Examples selected for trial-varying reconstructed shape. Display smoothing: Gaussian σ=50 ms; training uses unsmoothed 20-ms counts.\n'
             'These are fitted trials. Each column uses the same color scale for observed and reconstructed activity.', fontsize=9)
    fig.savefig(output / 'reconstruction_examples.png', dpi=180)
    plt.close(fig)
