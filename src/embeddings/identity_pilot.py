"""Matched-window neuron embeddings and descriptive animal/session diagnostics."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import build_model, load_model, checkpoint_identity, checkpoint_run_dir
from src.data.dataset import BrainsetsDataset
from src.data.io import require_compute
from src.training.sampling import session_starts, dense_window


@torch.inference_mode()
def extract(models, dataset, cfg, output):
    """Extract one trained encoder, or a matched initial/trained encoder pair."""
    if len(models) not in (1, 2):
        raise ValueError('Expected one trained encoder or an initial/trained pair')
    settings = cfg.identity_analysis
    tables, windows = [], []
    embeddings = [[] for _ in models]
    duration, bin_size = cfg.sampling.duration, cfg.sampling.bin_size
    n_bins = round(duration / bin_size)
    device = next(models[0].parameters()).device
    dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16}.get(cfg.precision)
    for key in dataset.keys():
        view = dataset.load_session(*key)
        try:
            starts = session_starts(view, duration)
            indices = np.unique(np.linspace(0, len(starts)-1, min(len(starts), settings.windows_per_session)).astype(int))
            starts = starts[indices]
            units = np.arange(view.n_units)
            sums = [np.zeros((view.n_units, cfg.model.dim), np.float64) for _ in models]
            support = np.zeros(view.n_units, np.int64)
            spike_counts = np.zeros(view.n_units, np.int64)
            fixed_rates = (torch.as_tensor(view.firing_rates_hz, device=device, dtype=torch.float32)
                           if any(model.rate_compression_power for model in models) else None)
            for offset in range(0, len(starts), settings.batch_size):
                batch_starts = starts[offset:offset+settings.batch_size]
                values = []
                for start in batch_starts:
                    active, counts = view.make_view(float(start), duration, bin_size)
                    values.append(dense_window(active, counts, units, n_bins))
                counts = np.stack(values)
                active = counts.sum(-1) > 0
                support += active.sum(0)
                spike_counts += counts.sum(axis=(0, 2)).astype(np.int64)
                tensor = torch.from_numpy(counts).to(device)
                for i, model in enumerate(models):
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        rate_inputs = ({'unit_rates_hz': fixed_rates[None].expand(len(batch_starts), -1)}
                                       if model.rate_compression_power else {})
                        encoded = model(tensor, **rate_inputs).embedding
                    embedding = encoded.float().cpu().numpy()
                    sums[i] += (embedding * active[..., None]).sum(0, dtype=np.float64)
            frame = view.units[['source_unit_row', 'id', 'animal', 'session', 'recording',
                                'label', 'ccf_acronym', 'decoder_label', 'drift_ptp', 'default_qc',
                                'ccf_ap', 'ccf_dv', 'ccf_ml']].copy()
            frame['recording_id'] = view.recording.path.stem
            frame['session_label'] = frame.session.str[:10] + ' · ' + frame.animal
            frame['active_windows'] = support
            frame['sampled_windows'] = len(starts)
            frame['sampled_firing_rate_hz'] = spike_counts / (len(starts)*duration)
            frame['hemisphere'] = np.where(frame.ccf_ml < 5700, 'Left', 'Right')
            frame['included_in_analysis'] = support > 0
            if fixed_rates is not None:
                frame['compression_rate_hz'] = fixed_rates.cpu().numpy()
            tables.append(frame)
            for target, summed in zip(embeddings, sums):
                target.append((summed / np.maximum(support[:, None], 1)).astype(np.float32))
            windows.extend(dict(recording_id=view.recording.path.stem,
                                source_start_s=float(start+view.origin_s), duration_s=duration) for start in starts)
            print(f'Encoded {view.recording.path.stem}: {view.n_units} units, {len(starts)} matched windows', flush=True)
        finally:
            view.close()
    frame = pd.concat(tables, ignore_index=True)
    embeddings = [np.concatenate(values) for values in embeddings]
    assert all(len(frame) == len(values) and np.isfinite(values).all() for values in embeddings)
    frame.to_csv(output/'unit_metadata.csv', index=False)
    pd.DataFrame(windows).to_csv(output/'sampled_windows.csv', index=False)
    names = ['trained'] if len(models) == 1 else ['initial', 'trained']
    np.savez_compressed(output/'neuron_embeddings.npz', **dict(zip(names, embeddings)))
    keep = frame.included_in_analysis.to_numpy()
    return (frame.loc[keep].reset_index(drop=True), *(values[keep] for values in embeddings))


def identity_scores(frame, values, neighbors):
    from sklearn.metrics import pairwise_distances, silhouette_score
    distances = pairwise_distances(values, metric='cosine')
    np.fill_diagonal(distances, np.inf)
    k = min(neighbors, len(frame)-1)
    nearest = np.argsort(distances, axis=1)[:, :k]
    rows = []
    for field in ('animal', 'recording_id'):
        labels = frame[field].to_numpy()
        scores = (labels[nearest] == labels[:, None]).mean(1)
        chance = (frame[field].map(frame[field].value_counts()).to_numpy()-1)/(len(frame)-1)
        rows.append(dict(grouping=field, candidate_pool='all_other_units', neighbors=k,
                         same_label_fraction=float(scores.mean()), random_neighbor_fraction=float(chance.mean()),
                         silhouette=float(silhouette_score(values, labels, metric='cosine'))))
    sessions = frame.recording_id.to_numpy()
    animals = frame.animal.to_numpy()
    distances[sessions[:, None] == sessions[None, :]] = np.inf
    assert np.isfinite(distances).sum(1).min() >= k
    nearest = np.argsort(distances, axis=1)[:, :k]
    scores = (animals[nearest] == animals[:, None]).mean(1)
    animal_n = frame.animal.map(frame.animal.value_counts()).to_numpy()
    session_n = frame.recording_id.map(frame.recording_id.value_counts()).to_numpy()
    chance = (animal_n-session_n)/(len(frame)-session_n)
    rows.append(dict(grouping='animal', candidate_pool='different_sessions_only', neighbors=k,
                     same_label_fraction=float(scores.mean()), random_neighbor_fraction=float(chance.mean()),
                     silhouette=np.nan))
    return rows


def plot_maps(frame, initial, trained, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from umap import UMAP
    settings = cfg.identity_analysis
    maps = {}
    for name, values in [('initial', initial), ('trained', trained)]:
        maps[name] = UMAP(n_neighbors=min(settings.neighbors, len(frame)-1), min_dist=settings.min_dist,
                          metric='cosine', random_state=settings.seed, n_jobs=1).fit_transform(values)
    coordinates = frame.copy()
    for name, xy in maps.items():
        coordinates[[name+'_umap_1', name+'_umap_2']] = xy
    coordinates.to_csv(output/'umap_coordinates.csv', index=False)
    order = np.random.default_rng(settings.seed).permutation(len(frame))
    animal_colors = dict(zip(sorted(frame.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E']))
    sessions = frame.session_label.drop_duplicates().tolist()
    session_colors = dict(zip(sessions, plt.get_cmap('tab20').colors[:len(sessions)]))
    cell_colors = {'D1':'#2378B5', 'D2':'#E58928', 'Unlabeled':'#C8CDD3'}
    region_colors = {'CP':'#449674', 'ACB':'#9467BD', 'Other':'#B9C0C7'}

    def categorical(ax, xy, column, palette, title):
        labels = column.to_numpy()
        ax.scatter(xy[order, 0], xy[order, 1], c=[palette[v] for v in labels[order]], s=9, alpha=.78, linewidths=0)
        if title.startswith('Cell type'):
            tagged = labels != 'Unlabeled'
            ax.scatter(xy[tagged, 0], xy[tagged, 1], c=[palette[v] for v in labels[tagged]], s=13, linewidths=0)
        handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5,
                          label=str(label)) for label, color in palette.items() if (labels==label).any()]
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.02), frameon=False, fontsize=8)
        ax.set_title(title, loc='left', fontsize=12, weight='bold')
        ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
        ax.spines[['top','right']].set_visible(False)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for row, name in enumerate(('initial','trained')):
        categorical(axes[row,0], maps[name], frame.animal, animal_colors, f'{name.capitalize()} encoder · animal')
        categorical(axes[row,1], maps[name], frame.session_label, session_colors, f'{name.capitalize()} encoder · session')
    fig.suptitle(f'Before / after {cfg.epochs} epochs · {cfg.sampling.duration:g}s context · {cfg.model.dropout:.0%} dropout · {len(frame):,} units', fontsize=17, y=.98)
    fig.text(.06,.035,f'Matched units and windows for both encoders (up to {settings.windows_per_session} windows/session). Each row shares coordinates; rows use separate UMAP fits.\nDescriptive in-sample diagnostics: session/animal labels are not training inputs.', fontsize=10, color='#596574')
    fig.subplots_adjust(left=.06,right=.81,bottom=.12,top=.91,wspace=.48,hspace=.25)
    fig.savefig(output/'animal_session_before_after.png',dpi=180,facecolor='white');plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    categorical(axes[0,0],maps['trained'],frame.label,cell_colors,'Cell type')
    categorical(axes[0,1],maps['trained'],frame.ccf_acronym.where(frame.ccf_acronym.isin(['CP','ACB']),'Other'),region_colors,'Anatomical region')
    categorical(axes[1,0],maps['trained'],frame.hemisphere,{'Left':'#377EB8','Right':'#E78A36'},'Hemisphere (CCF)')
    xy=maps['trained']; ax=axes[1,1]
    point=ax.scatter(xy[order,0],xy[order,1],c=np.log10(frame.sampled_firing_rate_hz.to_numpy()[order]+.01),cmap='viridis',s=9,linewidths=0)
    fig.colorbar(point,ax=ax,label='log10(rate in Hz + 0.01)',fraction=.045,pad=.025)
    ax.set(title='Sampled firing rate',xticks=[],yticks=[],xlabel='UMAP 1',ylabel='UMAP 2');ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'Trained representation · {cfg.sampling.duration:g}s context · {cfg.model.dropout:.0%} dropout · same coordinates in all panels',fontsize=17,y=.98)
    region_selection = ', '.join(cfg.data.regions) if cfg.data.regions else 'all regions'
    fig.text(.06,.035,f'Non-missing drift_ptp; SUA/MUA only; no default_qc; {region_selection}. One averaged embedding per unit.\nCell-type, region and hemisphere labels are annotations, not training targets.',fontsize=10,color='#596574')
    fig.subplots_adjust(left=.06,right=.87,bottom=.12,top=.91,wspace=.42,hspace=.25)
    fig.savefig(output/'trained_representation_annotations.png',dpi=180,facecolor='white');plt.close(fig)


def run(checkpoint):
    require_compute()
    model, config, saved = load_model(checkpoint, device='cuda')
    cfg = OmegaConf.create(config)
    if cfg.stage != 'pretrain' or cfg.get('checkpoint') or int(saved['epoch']) != 10:
        raise ValueError('This comparison requires a fresh ten-epoch checkpoint')
    torch.set_num_threads(cfg.cpu_threads)
    # Match NuCLRTrainer's CPU initialization exactly, before any CUDA transfer.
    torch.manual_seed(cfg.seed)
    initial = build_model(cfg).to('cuda').eval()
    initial.attention_chunk_size = cfg.attention_chunk_size
    dataset = BrainsetsDataset(cfg.data, cfg.get('cohort'))
    if dataset.fingerprint != saved['data_fingerprint']:
        raise ValueError('Analysis data or selection differs from the training checkpoint')
    output = checkpoint_run_dir(checkpoint)/'identity_analysis'
    output.mkdir(exist_ok=False)
    frame, before, after = extract([initial, model], dataset, cfg, output)
    rows = []
    for name, values in [('initial',before),('trained',after)]:
        rows.extend(dict(encoder=name, **row) for row in identity_scores(frame,values,cfg.identity_analysis.neighbors))
    scores = pd.DataFrame(rows)
    scores.to_csv(output/'identity_scores.csv',index=False)
    (output/'provenance.json').write_text(json.dumps(dict(
        **checkpoint_identity(checkpoint), data_fingerprint=dataset.fingerprint,
        pooling='Mean pre-projector embeddings over sampled windows with at least one spike per unit; all selected units are population context',
        selection=OmegaConf.to_container(cfg.data,resolve=True),
        analysis=OmegaConf.to_container(cfg.identity_analysis,resolve=True),
        contrastive_loss=OmegaConf.to_container(cfg.loss,resolve=True),
        input_transform=dict(rate_compression_power=model.rate_compression_power,
                             rate_reference_hz=model.rate_reference_hz,
                             rate_source='Full eligible recording intervals; fixed per neuron'),
        baseline='Same architecture initialized with training seed before any optimization',
        interpretation='Descriptive training-cohort geometry; not held-out session generalization',
        units_analyzed=len(frame)),indent=2)+'\n')
    plot_maps(frame,before,after,cfg,output)
    import matplotlib.pyplot as plt
    history = pd.read_csv(checkpoint_run_dir(checkpoint)/'training_history.csv')
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(history.epoch,history.train_loss,'o-');axes[0].set(xlabel='Epoch',ylabel='Training contrastive loss')
    axes[1].plot(history.epoch,history.train_retrieval_accuracy*100,'o-',label='Retrieval')
    axes[1].plot(history.epoch,history.train_retrieval_chance*100,'--',label='Chance')
    axes[1].set(xlabel='Epoch',ylabel='Training retrieval accuracy (%)');axes[1].legend(frameon=False)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(output/'training_curves.png',dpi=180,facecolor='white');plt.close(fig)
    print(scores.to_string(index=False))
    print(f'Completed identity analysis: {output}',flush=True)
