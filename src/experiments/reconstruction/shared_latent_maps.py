"""Joint decoder and neuron UMAPs for a shared multi-session reconstruction model."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from umap import UMAP

from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction


def plot_metadata(frame, output, title, note, rate_label, seed, *,
                  categories=None, rate_field="firing_rate_hz", rate_max=None, rate_log=True, palette_overrides=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import Normalize

    palettes = {
        'animal': dict(zip(sorted(frame.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E'])),
        'session': dict(zip(sorted(frame.session.unique()), plt.get_cmap('tab20').colors)),
        'cell_type': {'D1': '#8E44AD', 'D2': '#15976E', 'Untagged': '#BFC4CA'},
        'outcome': {'Reward': '#319A78', 'Omission': '#B577B9'},
        'choice': {'Left': '#2378B5', 'Right': '#E58928'},
        'interaction': {'Left · reward': '#0072B2', 'Right · reward': '#D55E00',
                        'Left · omission': '#56B4E9', 'Right · omission': '#CC79A7'},
    }
    if palette_overrides is not None:
        palettes.update(palette_overrides)
    order = np.random.default_rng(seed).permutation(len(frame))
    points = frame.iloc[order]
    x, y = points[['umap_1', 'umap_2']].to_numpy().T
    size, alpha = (13, .85) if len(frame) < 2000 else ((6, .65) if len(frame) < 10000 else (1.2, .42))
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    if categories is None:
        categories = [('animal', 'Animal'), ('session', 'Session'), ('cell_type', 'Cell type')]
    for ax, (field, label) in zip(axes.flat[:3], categories):
        palette = palettes[field]
        if set(frame[field])-set(palette):
            raise ValueError(f'Unexpected labels in {field}')
        ax.scatter(x, y, c=points[field].map(palette), s=size, alpha=alpha, linewidths=0)
        handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=6, label=name)
                   for name, color in palette.items()]
        ax.legend(handles=handles, bbox_to_anchor=(1.01, 1), loc='upper left', frameon=False, fontsize=9)
        ax.set_title(label, fontsize=15)
    rates = points[rate_field].to_numpy()
    colors = np.log1p(rates) if rate_log else rates
    maximum = float(rates.max()) if rate_max is None else rate_max
    norm = Normalize(vmin=0., vmax=np.log1p(maximum) if rate_log else maximum)
    axes.flat[3].scatter(x, y, c=colors, cmap='viridis', norm=norm,
                         s=size, alpha=alpha, linewidths=0)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=axes.flat[3],
                       fraction=.045, pad=.03)
    if rate_log:
        ticks = np.array([0, 1, 3, 10, 30, 100, 300])
        ticks = ticks[ticks <= maximum]
        bar.set_ticks(np.log1p(ticks), labels=[str(t) for t in ticks])
    rate_units = 'Population mean firing rate (Hz / neuron)' if rate_field == 'population_rate_hz' else 'Observed firing rate (Hz)'
    bar.set_label(rate_units + ('; log color scale' if rate_log else ''))
    axes.flat[3].set_title(rate_label, fontsize=15)
    for ax in axes.flat:
        ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(x.min()-.03*np.ptp(x), x.max()+.03*np.ptp(x))
        ax.set_ylim(y.min()-.03*np.ptp(y), y.max()+.03*np.ptp(y))
    fig.suptitle(title, fontsize=20, weight='bold', y=.98)
    fig.text(.5, .94, f'{len(frame):,} points · {frame.session.nunique()} sessions · same coordinates in all four panels',
             ha='center', fontsize=12)
    fig.text(.065, .025, note, fontsize=10, color='#526171')
    fig.subplots_adjust(left=.065, right=.83, top=.88, bottom=.12, hspace=.25, wspace=.43)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


@torch.inference_mode()
def extract(cfg, saved):
    source = Path(cfg.source)
    train_cfg = OmegaConf.create(saved['config'])
    model = FrozenIdentityReconstruction(train_cfg.backbone, **OmegaConf.to_container(train_cfg.model)).to(cfg.device).eval()
    model.load_state_dict(saved['model'], strict=True)
    if not isinstance(model.decoder[-1], torch.nn.Linear):
        raise ValueError('Expected a final linear response decoder')
    inventory = pd.read_csv(source/'recordings.csv', dtype={'session': str})
    rng = np.random.default_rng(cfg.seed)
    neurons, pairs, identity_arrays, hidden_arrays = [], [], [], []
    total_pairs = 0
    duration = float(train_cfg.data.response_stop_s-train_cfg.data.response_start_s)
    for item in inventory.itertuples():
        units = pd.read_csv(source/'recordings'/item.session/'units.csv')
        trials = pd.read_csv(source/'recordings'/item.session/'trials.csv')
        with np.load(source/'epochs'/f'epoch_{saved["epoch"]:02d}'/f'{item.session}_embeddings.npz') as arrays:
            identity, states = arrays['static_embeddings'].copy(), arrays['trial_latents'].copy()
        if identity.shape != (len(units), model.backbone.dim) or len(states) != len(trials):
            raise ValueError('Neuron/trial metadata and saved latent order disagree')
        with np.load(source/'cache'/f'{item.session}.npz') as arrays:
            trial_rates = arrays['counts'].sum(-1, dtype=np.float64)/duration
        contexts = np.load(source/'cache'/'identity_contexts'/f'{item.session}.npy', mmap_mode='r')
        mean_rates = contexts.sum(axis=(0, 2), dtype=np.float64)/(len(contexts)*20.)
        frame = pd.DataFrame(dict(session=item.session, animal=str(item.recording_id).split('_')[0],
            unit_id=units.id, source_unit_row=units.source_unit_row,
            cell_type=units.label.replace({'Unlabeled': 'Untagged'}), region=units.ccf_acronym,
            firing_rate_hz=mean_rates))
        neurons.append(frame); identity_arrays.append(identity)
        count = min(cfg.trials_per_neuron, len(trials))
        unit_rows = np.repeat(np.arange(len(units)), count)
        trial_rows = np.concatenate([np.sort(rng.choice(len(trials), count, replace=False)) for _ in units.index])
        pair = frame.iloc[unit_rows].reset_index(drop=True).rename(columns={'firing_rate_hz': 'neuron_mean_rate_hz'})
        pair['trial_row'] = trial_rows
        pair['stored_trial_index'] = trials.stored_trial_index.to_numpy()[trial_rows]
        pair['firing_rate_hz'] = trial_rates[trial_rows, unit_rows]
        pair['condition'] = trials.condition.to_numpy()[trial_rows]
        pairs.append(pair)
        hidden = np.empty((len(pair), model.decoder[-1].in_features), np.float32)
        for start in range(0, len(pair), cfg.decoder_batch_size):
            rows = slice(start, start+cfg.decoder_batch_size)
            z = torch.from_numpy(identity[unit_rows[rows]]).to(cfg.device)
            t = torch.from_numpy(states[trial_rows[rows]]).to(cfg.device)
            with torch.autocast(cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                features = model.decoder[:-1](torch.cat((z, t), dim=-1))
                # This verifies the exact requested location: applying only the last
                # linear layer recovers the normal decoder prediction.
                torch.testing.assert_close(model.decoder[-1](features), model.decode(z, t), rtol=0, atol=0)
            hidden[rows] = features.float().cpu().numpy()
        hidden_arrays.append(hidden)
        total_pairs += len(trials)*len(units)
        print(f'{item.session}: {len(units)} neurons, {len(pair):,} sampled pairs', flush=True)
    neuron_frame, pair_frame = pd.concat(neurons, ignore_index=True), pd.concat(pairs, ignore_index=True)
    if neuron_frame.duplicated(['session', 'unit_id']).any() or pair_frame.duplicated(['session', 'unit_id', 'trial_row']).any():
        raise ValueError('Duplicated neuron or neuron-trial identifiers')
    return neuron_frame, np.concatenate(identity_arrays), pair_frame, np.concatenate(hidden_arrays), total_pairs


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    saved = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    if saved['smoke'] or saved['epoch'] != saved['config']['epochs']:
        raise ValueError('Use a completed production reconstruction run')
    if cfg.trials_per_neuron < 1:
        raise ValueError('trials_per_neuron must be positive')
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output/'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    torch.set_float32_matmul_precision('high')
    neuron_frame, identities, pair_frame, hidden, all_pairs = extract(cfg, saved)
    if not np.isfinite(identities).all() or not np.isfinite(hidden).all():
        raise ValueError('Nonfinite latent features')
    summaries = []
    for name, frame, values in [('neuron', neuron_frame, identities), ('joint', pair_frame, hidden)]:
        explained = 1.
        input_dim = values.shape[1]
        if name == 'joint':
            pca = PCA(n_components=cfg.joint_pca_dimensions, svd_solver='randomized', random_state=cfg.seed)
            values = pca.fit_transform(values)
            explained = float(pca.explained_variance_ratio_.sum())
            pd.DataFrame(dict(component=np.arange(1, len(pca.explained_variance_ratio_)+1),
                              variance_explained=pca.explained_variance_ratio_)).to_csv(output/'joint_pca_variance.csv', index=False)
        print(f'Fitting {name} UMAP: {len(values):,} points × {values.shape[1]} dimensions; retained variance={explained:.4%}', flush=True)
        xy = UMAP(n_neighbors=cfg.umap.neighbors, min_dist=cfg.umap.min_dist,
                  metric=cfg.umap.metric, n_epochs=cfg.umap.epochs, random_state=cfg.seed,
                  n_jobs=1).fit_transform(values)
        if not np.isfinite(xy).all():
            raise ValueError('Nonfinite UMAP coordinates')
        frame['umap_1'], frame['umap_2'] = xy.T
        frame.to_csv(output/f'{name}_umap_coordinates.csv', index=False)
        if name == 'neuron':
            title = f'Neuron latents · fine-tuned NuCLR · epoch {saved["epoch"]}'
            note = ('One point per neuron: 128D session-averaged nuCLR identity, with the same layer normalization used by reconstruction.\n'
                    'Rate: mean over all eligible nonoverlapping 20-second context windows. All 1,016 CP/ACB neurons; April 8 included.')
            rate_label = 'Mean neuron firing rate'
        else:
            title = f'Joint neuron–trial latents · before final linear layer · epoch {saved["epoch"]}'
            note = (f'One point per neuron × trial: 256D post-GELU decoder features; {cfg.trials_per_neuron} randomly sampled trials per neuron '
                    f'({len(frame):,} / {all_pairs:,} pairs).\n'
                    f'UMAP uses {cfg.joint_pca_dimensions} unwhitened PCs ({explained:.1%} variance). Rate: observed spikes / 3.5 s around bout onset. '
                    'Saved fixed-mask trial latents; no retraining.')
            rate_label = 'Neuron × trial firing rate'
        note += f'\nCosine UMAP: {cfg.umap.neighbors} neighbors, minimum distance {cfg.umap.min_dist}; metadata only colors the points.'
        plot_metadata(frame, output/f'{name}_umap_metadata.png', title, note, rate_label, cfg.seed)
        summaries.append(dict(space=name, points=len(frame), original_dimensions=input_dim,
                              umap_input_dimensions=values.shape[1], retained_variance=explained,
                              available_pairs=all_pairs if name == 'joint' else len(frame)))
    pd.DataFrame(summaries).to_csv(output/'projection_summary.csv', index=False)
    print(f'Completed: {output}', flush=True)
