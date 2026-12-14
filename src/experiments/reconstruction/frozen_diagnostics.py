"""Inspect reconstruction quality and session mixing of a shared-encoder run."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf


def run(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from src.experiments.reconstruction.frozen_neighbors import label_agreement
    from umap import UMAP
    from scipy.stats import spearmanr
    from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction
    from src.experiments.reconstruction.pooled_data import load_cached, response_masks
    from src.training.cross_session_geometry import trial_substitution_harm
    from src.training.pooled_geometry import reconstruction_geometry_loss

    output = Path(output)
    saved = torch.load(output/'checkpoint.pt', map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(saved['config'])
    fine_tuned = 'identity_model' in saved
    if saved['smoke'] or saved['epoch'] != cfg.epochs:
        raise ValueError('Diagnostics require the completed nonsmoke run')
    torch.set_num_threads(cfg.cpu_threads)
    directory = output/'trial_latent_analysis'/f'epoch_{saved["epoch"]:03d}'
    directory.mkdir(parents=True, exist_ok=True)
    epoch_dir = output/'epochs'/f'epoch_{saved["epoch"]:02d}'
    inventory = pd.read_csv(output/'recordings.csv', dtype={'session': str})
    tables, arrays, identity_arrays = [], [], {}
    for item in inventory.itertuples():
        table = pd.read_csv(output/'recordings'/item.session/'trials.csv')
        table['session'] = item.session
        table['animal'] = item.recording_id.split('_')[0]
        table['outcome_label'] = np.where(table.rewarded.eq(1), 'Reward', 'Omission')
        table['choice_label'] = np.where(table.animal_response.eq(0), 'Left', 'Right')
        with np.load(epoch_dir/f'{item.session}_embeddings.npz') as encoded:
            states = encoded['trial_latents'].copy()
            identity_arrays[item.session] = encoded['static_embeddings'].copy()
        if len(states) != len(table) or not np.isfinite(states).all():
            raise ValueError('Trial latents and metadata disagree')
        tables.append(table); arrays.append(states)
    frame = pd.concat(tables, ignore_index=True)
    values = np.concatenate(arrays)
    metrics, _ = label_agreement(values, frame)
    metrics.to_csv(directory/'neighbor_label_agreement.csv', index=False)
    xy = UMAP(n_neighbors=30, min_dist=.15, metric='cosine', random_state=17, n_jobs=1).fit_transform(values)
    frame['umap_1'], frame['umap_2'] = xy.T
    frame.to_csv(directory/'trial_coordinates.csv', index=False)
    palette_sessions = dict(zip(inventory.session, plt.get_cmap('tab20').colors))
    palettes = [palette_sessions,
                dict(zip(sorted(frame.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E'])),
                {'Reward': '#319A78', 'Omission': '#B577B9'}, {'Left': '#2378B5', 'Right': '#E58928'}]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    order = np.random.default_rng(17).permutation(len(frame))
    for ax, field, palette, title in zip(axes.flat, ['session', 'animal', 'outcome_label', 'choice_label'],
                                       palettes, ['Session', 'Animal', 'Outcome', 'Choice']):
        labels = frame[field].to_numpy()
        ax.scatter(*xy[order].T, c=[palette[v] for v in labels[order]], s=7, alpha=.65, linewidths=0)
        handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5, label=label)
                   for label, color in palette.items()]
        ax.legend(handles=handles, bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False, fontsize=9)
        ax.set(title=title, xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
        ax.spines[['top', 'right']].set_visible(False)
    stage = 'fine-tuning' if fine_tuned else 'reconstruction'
    identity_label = 'fine-tuned' if fine_tuned else 'frozen'
    title = f'Shared trial representations after {saved["epoch"]} {stage} epochs'
    if fine_tuned and not cfg.get('initial_reconstruction'):
        title = f'Fresh reconstruction + fine-tuned NuCLR · {saved["epoch"]} epochs'
    if cfg.get('neighbors'):
        title = f'Global cross-session donor reconstruction · {saved["epoch"]} epochs'
    if not cfg.model.get('identity_conditioned_pooling', True):
        title = f'Activity-only trial pooling + trainable NuCLR · {saved["epoch"]} epochs'
    fig.suptitle(title, fontsize=19, weight='bold', y=.98)
    fig.text(.5, .935, f'{len(frame):,} trials · {len(inventory)} sessions · {identity_label} session-averaged NuCLR neuron features', ha='center', fontsize=12)
    objective = 'direct cross-session donor reconstruction' if cfg.get('neighbors') else 'cross-session substitution geometry'
    fig.text(.06, .035, 'Identical UMAP coordinates in every panel. One point per trial; fixed-mask familiar-trial diagnostics.\n'
             f'One shared trial encoder/decoder with {objective}; session mixing is evaluated.', fontsize=10, color='#526171')
    fig.subplots_adjust(left=.06, right=.82, top=.88, bottom=.12, hspace=.25, wspace=.45)
    fig.savefig(directory/'trial_latents_by_session_and_task.png', dpi=180, facecolor='white'); plt.close(fig)

    # Audit distance versus substitution harm; this is a diagnostic, not necessarily the training objective.
    model = FrozenIdentityReconstruction(cfg.backbone, **OmegaConf.to_container(cfg.model)).eval()
    model.load_state_dict(saved['model'])
    records = load_cached(cfg, output)
    groups, trial_values, sessions = [], [], []
    rng = np.random.default_rng(1701)
    for i, (key, record) in enumerate(records.items()):
        rows = np.sort(rng.choice(len(record['trials']), min(8, len(record['trials'])), replace=False))
        neurons = np.sort(rng.choice(len(record['units']), min(cfg.evaluation.geometry_neurons, len(record['units'])), replace=False))
        mask = response_masks(record['targets'].shape, cfg.masking.fraction,
                              cfg.masking.block_bins, cfg.seed+10000+i)
        groups.append((torch.from_numpy(identity_arrays[key][neurons]),
                       record['targets'][rows][:, neurons], mask[rows][:, neurons]))
        with np.load(epoch_dir/f'{key}_embeddings.npz') as encoded:
            trial_values.append(torch.from_numpy(encoded['trial_latents'][rows].copy()))
        sessions.extend([key]*len(rows))
    states = torch.cat(trial_values)
    with torch.inference_mode():
        harm = trial_substitution_harm(model, groups, states)
        _, stats = reconstruction_geometry_loss(states, harm, cfg.geometry)
        distance = torch.cdist(states, states).numpy()
    sessions = np.array(sessions)
    upper = np.triu(np.ones(harm.shape, bool), 1)
    rows = []
    for name, mask in [('cross_session', upper & (sessions[:, None] != sessions[None, :])),
                       ('within_session', upper & (sessions[:, None] == sessions[None, :]))]:
        rows.append(dict(candidate_pool=name, pairs=int(mask.sum()),
                         distance_harm_spearman=float(spearmanr(distance[mask], harm.numpy()[mask]).statistic),
                         mean_substitution_harm=float(harm.numpy()[mask].mean())))
    pd.DataFrame(rows).to_csv(directory/'cross_session_geometry_audit.csv', index=False)
    pd.DataFrame([stats]).to_csv(directory/'mixed_session_ranking.csv', index=False)

    if fine_tuned:
        from sklearn.neighbors import NearestNeighbors
        neuron_frames, before, after = [], [], []
        for item in inventory.itertuples():
            units = pd.read_csv(output/'recordings'/item.session/'units.csv')
            units['session'] = item.session
            units['animal'] = item.recording_id.split('_')[0]
            neuron_frames.append(units)
            with np.load(output/'epochs'/'epoch_00'/f'{item.session}_embeddings.npz') as encoded:
                before.append(encoded['static_embeddings'].copy())
            after.append(identity_arrays[item.session])
        units = pd.concat(neuron_frames, ignore_index=True)
        neuron_metrics = []
        for stage, values in [('before', np.concatenate(before)), ('after', np.concatenate(after))]:
            candidates = NearestNeighbors(n_neighbors=16, metric='cosine').fit(values).kneighbors(values, return_distance=False)
            nearest = np.stack([row[row != i][:15] for i, row in enumerate(candidates)])
            for field in ['session', 'animal', 'label', 'ccf_acronym']:
                labels = units[field].fillna('Unknown').astype(str)
                agreement = (labels.to_numpy()[nearest] == labels.to_numpy()[:, None]).mean()
                chance = ((labels.map(labels.value_counts())-1)/(len(labels)-1)).mean()
                neuron_metrics.append(dict(stage=stage, grouping=field, neighbors=15,
                                           agreement=agreement, random_expectation=chance))
        pd.DataFrame(neuron_metrics).to_csv(directory/'neuron_neighbor_before_after.csv', index=False)

    history = pd.read_csv(output/'training_history.csv')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(history.epoch, history.reconstruction_loss, label='Training')
    diagnostic = history.dropna(subset=['diagnostic_mse'])
    axes[0].plot(diagnostic.epoch, diagnostic.diagnostic_mse, 'o-', label='Fixed-mask diagnostic')
    axes[0].set(title='Masked reconstruction MSE', xlabel='Epoch', ylabel='Normalized squared error')
    axes[0].legend(frameon=False)
    if 'trial_neighbor_loss' in history:
        for field in ['trial_neighbor_loss', 'neuron_neighbor_loss']:
            axes[1].plot(history.epoch, history[field], label=field.replace('_', ' '))
        axes[1].set(title='Cross-session donor reconstruction', xlabel='Epoch', ylabel='Normalized squared error')
        axes[1].legend(frameon=False)
    else:
        axes[1].plot(history.epoch, history.trial_geometry_loss)
        axes[1].set(title='Cross-session trial geometry', xlabel='Epoch', ylabel='Ranking loss')
    axes[2].plot(diagnostic.epoch, diagnostic.trial_variation_r2, 'o-', label='Trial variation')
    axes[2].plot(diagnostic.epoch, diagnostic.temporal_shape_r2, 'o-', label='Temporal shape')
    axes[2].axhline(0, color='#999999', lw=.8)
    axes[2].set(title='Familiar-trial reconstruction', xlabel='Epoch', ylabel='Mean across session-median R²')
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(directory/'training_summary.png', dpi=180, facecolor='white'); plt.close(fig)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'Completed trial latent diagnostics: {directory}')
