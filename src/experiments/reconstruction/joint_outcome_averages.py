"""Average each neuron's pre-output decoder features over reward and omission trials."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from umap import UMAP

from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction


def plot_pairs(frame, output, epoch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.colors import Normalize

    palettes = {
        'outcome': {'Reward': '#319A78', 'Omission': '#B577B9'},
        'animal': dict(zip(sorted(frame.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E'])),
        'session': dict(zip(sorted(frame.session.unique()), plt.get_cmap('tab20').colors)),
        'cell_type': {'D1': '#8E44AD', 'D2': '#15976E', 'Untagged': '#BFC4CA'},
    }
    segments = [g[['umap_1', 'umap_2']].to_numpy() for _, g in frame.groupby(['session', 'unit_id'], sort=False)]
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    fields = [('outcome', 'Reward–omission pairs'), ('animal', 'Animal'), ('session', 'Session'),
              ('cell_type', 'Cell type'), ('neuron_rate_hz', 'Neuron firing rate · outcome average'),
              ('population_rate_hz', 'Population firing rate · outcome average')]
    markers = {'Reward': 'o', 'Omission': '^'}
    for ax, (field, title) in zip(axes.flat, fields):
        if field == 'outcome':
            ax.add_collection(LineCollection(segments, colors='#657385', linewidths=.55, alpha=.25, zorder=0))
        numeric = field.endswith('_hz')
        norm = Normalize(0, np.log1p(frame[field].max())) if numeric else None
        for label, marker in markers.items():
            points = frame[frame.outcome.eq(label)]
            colors = np.log1p(points[field]) if numeric else points[field].map(palettes[field])
            ax.scatter(points.umap_1, points.umap_2, c=colors, marker=marker, s=13,
                       alpha=.8, linewidths=0, **({'cmap':'viridis', 'norm':norm} if numeric else {}))
        if numeric:
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=ax, fraction=.045, pad=.03)
            ticks = np.array([0, 1, 3, 10, 30, 100])
            ticks = ticks[ticks <= frame[field].max()]
            bar.set_ticks(np.log1p(ticks), labels=[str(t) for t in ticks])
            bar.set_label('Hz; log color scale' if field == 'neuron_rate_hz' else 'Hz / neuron; log color scale')
        else:
            handles = [Line2D([], [], linestyle='', marker=markers.get(label, 'o'), color=color,
                              markersize=5, label=label) for label, color in palettes[field].items()]
            ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
        ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(frame.umap_1.min()-.03*np.ptp(frame.umap_1), frame.umap_1.max()+.03*np.ptp(frame.umap_1))
        ax.set_ylim(frame.umap_2.min()-.03*np.ptp(frame.umap_2), frame.umap_2.max()+.03*np.ptp(frame.umap_2))
    fig.suptitle(f'Two joint latents per neuron · reward and omission · epoch {epoch}', fontsize=21, weight='bold', y=.98)
    fig.text(.5, .94, '1,016 neurons × 2 outcomes = 2,032 points · circles: reward · triangles: omission · same coordinates in every panel', ha='center', fontsize=13)
    note = ('Arithmetic means of 256D decoder features immediately before the final linear layer, using ALL eligible trials for each outcome.\n'
            'All 438,013 neuron–trial pairs contribute; choices are pooled in their observed proportions. Averaging happens before UMAP, with no PCA.\n'
            'Thin lines connect the same neuron. Rates use the −0.5 to +3 s bout-aligned window; population rate averages retained neurons. UMAP: cosine, 30 neighbors, min_dist 0.15.')
    fig.text(.045, .025, note, fontsize=10, color='#526171')
    fig.subplots_adjust(left=.045, right=.9, top=.88, bottom=.14, hspace=.28, wspace=.55)
    fig.savefig(output/'joint_outcome_umap.png', dpi=180, facecolor='white')
    plt.close(fig)


@torch.inference_mode()
def run(source, device='cuda', seed=17):
    source = Path(source)
    saved = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(saved['config'])
    if saved['smoke'] or saved['epoch'] != cfg.epochs:
        raise ValueError('Use a completed reconstruction run')
    output = source/'joint_outcome_averages'
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    model = FrozenIdentityReconstruction(cfg.backbone, **OmegaConf.to_container(cfg.model)).to(device).eval()
    model.load_state_dict(saved['model'])
    if not isinstance(model.decoder[-1], torch.nn.Linear):
        raise ValueError('Expected a final linear decoder')
    vectors, tables = [], []
    for item in pd.read_csv(source/'recordings.csv', dtype={'session':str}).itertuples():
        units = pd.read_csv(source/'recordings'/item.session/'units.csv')
        trials = pd.read_csv(source/'recordings'/item.session/'trials.csv')
        with np.load(source/'epochs'/f'epoch_{saved["epoch"]:02d}'/f'{item.session}_embeddings.npz') as arrays:
            identity = torch.from_numpy(arrays['static_embeddings'].copy()).to(device)
            states = torch.from_numpy(arrays['trial_latents'].copy()).to(device)
        if len(identity) != len(units) or len(states) != len(trials) or not trials.rewarded.isin([0, 1]).all():
            raise ValueError('Latents, metadata, or outcomes disagree')
        with np.load(source/'cache'/f'{item.session}.npz') as arrays:
            rates = arrays['counts'].sum(-1, dtype=np.float64)/float(cfg.data.response_stop_s-cfg.data.response_start_s)
        for outcome, value in [('Reward', 1), ('Omission', 0)]:
            selected = np.flatnonzero(trials.rewarded.eq(value))
            if not len(selected):
                raise ValueError(f'Missing {outcome} trials in {item.session}')
            total = torch.zeros((len(units), model.decoder[-1].in_features), device=device, dtype=torch.float64)
            prediction_total = torch.zeros((len(units), model.response_bins), device=device, dtype=torch.float64)
            for start in range(0, len(selected), 16):
                state = states[torch.as_tensor(selected[start:start+16], device=device)]
                combined = torch.cat((identity[None].expand(len(state), -1, -1),
                                      state[:, None].expand(-1, len(identity), -1)), dim=-1)
                # FP32 keeps the final-linear averaging identity numerically checkable.
                hidden = model.decoder[:-1](combined)
                total += hidden.double().sum(0)
                prediction_total += model.predict(identity, state).double().sum(0)
            mean = (total/len(selected)).float()
            torch.testing.assert_close(model.decoder[-1](mean), (prediction_total/len(selected)).float(), rtol=2e-5, atol=2e-6)
            vectors.append(mean.cpu().numpy())
            tables.append(pd.DataFrame(dict(session=item.session, animal=str(item.recording_id).split('_')[0],
                unit_id=units.id, source_unit_row=units.source_unit_row,
                cell_type=units.label.replace({'Unlabeled':'Untagged'}), outcome=outcome,
                trials=len(selected), left_trials=int(trials.iloc[selected].animal_response.eq(0).sum()),
                right_trials=int(trials.iloc[selected].animal_response.eq(1).sum()),
                neuron_rate_hz=rates[selected].mean(0), population_rate_hz=rates[selected].mean())))
        print(f'{item.session}: {len(units)} paired neuron vectors; all {len(trials)} trials included.', flush=True)
    frame = pd.concat(tables, ignore_index=True)
    values = np.concatenate(vectors)
    if not np.isfinite(values).all() or not frame.groupby(['session','unit_id']).outcome.nunique().eq(2).all():
        raise ValueError('Need exactly two finite outcome averages per neuron')
    np.savez_compressed(output/'joint_outcome_latents.npz', embeddings=values,
        session=frame.session.to_numpy(str), unit_id=frame.unit_id.to_numpy(), outcome=frame.outcome.to_numpy(str))
    xy = UMAP(n_neighbors=30, min_dist=.15, metric='cosine', random_state=seed, n_jobs=1).fit_transform(values)
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite UMAP coordinates')
    frame['umap_1'], frame['umap_2'] = xy.T
    frame.to_csv(output/'joint_outcome_umap_coordinates.csv', index=False)
    plot_pairs(frame, output, saved['epoch'])
    print(f'Completed {len(frame):,} outcome averages from {int(frame.trials.sum()):,} neuron-trial pairs: {output}', flush=True)
