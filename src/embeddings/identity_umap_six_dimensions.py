"""Six-dimensional UMAP of the original nuCLR neuron embeddings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from umap import UMAP


def run(folder):
    folder = Path(folder)
    metadata = pd.read_csv(folder/'unit_metadata.csv', dtype={'animal': str})
    frame = pd.read_csv(folder/'umap_coordinates_excluding_2025-04-08.csv', dtype={'animal': str})
    keys = ['recording_id', 'source_unit_row']
    source_index = pd.MultiIndex.from_frame(metadata[keys])
    target_index = pd.MultiIndex.from_frame(frame[keys])
    if not source_index.is_unique or not target_index.is_unique:
        raise ValueError('Expected unique neuron identities')
    rows = source_index.get_indexer(target_index)
    if (rows < 0).any() or frame.session.str.startswith('2025-04-08').any():
        raise ValueError('Expected the same April-8-excluded neuron selection')
    with np.load(folder/'neuron_embeddings.npz') as arrays:
        values = arrays['trained'][rows].copy()
    if values.shape != (len(frame), 128) or not np.isfinite(values).all() or not (np.linalg.norm(values, axis=1) > 0).all():
        raise ValueError('Expected finite, nonzero 128D original nuCLR embeddings')
    provenance = json.loads((folder/'provenance.json').read_text())
    settings = provenance['analysis']
    print(f'Fitting one 6D cosine UMAP for {len(frame)} neurons; neighbors={settings["neighbors"]}, '
          f'min_dist={settings["min_dist"]}, seed={settings["seed"]}', flush=True)
    coordinates = UMAP(n_components=6, n_neighbors=settings['neighbors'], min_dist=settings['min_dist'],
                       metric='cosine', random_state=settings['seed'], n_jobs=1).fit_transform(values)
    if coordinates.shape != (len(frame), 6) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid six-dimensional UMAP output')
    frame = frame.drop(columns=['trained_umap_1', 'trained_umap_2'])
    for index in range(6):
        frame[f'umap_{index+1}'] = coordinates[:, index]
    output = folder/'umap_6d'
    output.mkdir(exist_ok=False)
    frame.to_csv(output/'neuron_coordinates.csv', index=False)
    rate_compressed = bool(provenance.get('input_transform', {}).get('rate_compression_power', 0))
    rate_matched = provenance.get('contrastive_loss', {}).get('negative_rate_bandwidth') is not None
    plot(frame, output, settings, anatomy=False, rate_compressed=rate_compressed, rate_matched=rate_matched)
    plot(frame, output, settings, anatomy=True, rate_compressed=rate_compressed, rate_matched=rate_matched)
    print(f'Saved six coordinates per neuron and paired-axis figures: {output}', flush=True)


def plot(frame, output, settings, anatomy, rate_compressed=False, rate_matched=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.lines import Line2D

    palettes = {
        'animal': dict(zip(sorted(frame.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E'])),
        'session_label': dict(zip(frame.session_label.drop_duplicates(), plt.get_cmap('tab20').colors)),
        'label': {'Unlabeled': '#C8CDD3', 'D1': '#2378B5', 'D2': '#E58928'},
        'ccf_acronym': {'CP': '#1F77B4', 'ACB': '#AEC7E8'},
    }
    fields = ([('ccf_acronym', 'CP / ACB'), ('ccf_ap', 'Anterior–posterior'),
               ('ccf_dv', 'Dorsal–ventral'), ('ccf_ml', 'Medial–lateral')]
              if anatomy else [('animal', 'Animal'), ('session_label', 'Session'),
                               ('label', 'Cell type'), ('sampled_firing_rate_hz', 'Firing rate')])
    fig, axes = plt.subplots(4, 3, figsize=(18, 17))
    shuffled = frame.iloc[np.random.default_rng(0).permutation(len(frame))]
    for row, (field, title) in enumerate(fields):
        points = shuffled
        if field == 'label':
            points = pd.concat([shuffled[shuffled.label.eq('Unlabeled')], shuffled[shuffled.label.ne('Unlabeled')]])
        numeric = field not in palettes
        norm = None
        if numeric:
            norm = (LogNorm(frame[field].min(), frame[field].max()) if field == 'sampled_firing_rate_hz'
                    else Normalize(frame[field].min(), frame[field].max()))
        for column, (x, y) in enumerate([(1, 2), (3, 4), (5, 6)]):
            ax = axes[row, column]
            colors = points[field] if numeric else points[field].map(palettes[field])
            ax.scatter(points[f'umap_{x}'], points[f'umap_{y}'], c=colors, s=12, linewidths=0, alpha=.85,
                       **({'norm': norm, 'cmap': 'viridis'} if numeric else {}))
            ax.set(title=title, xlabel=f'UMAP {x}', ylabel=f'UMAP {y}', xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
            if column == 2:
                if numeric:
                    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=ax, fraction=.045, pad=.04)
                    if field == 'sampled_firing_rate_hz':
                        ticks = [v for v in [1, 2, 5, 10, 20, 50, 100] if frame[field].min() <= v <= frame[field].max()]
                        bar.set_ticks(ticks, labels=[str(v) for v in ticks])
                        bar.minorticks_off()
                    bar.set_label('Hz; log scale' if field == 'sampled_firing_rate_hz' else 'CCF coordinate (µm)')
                else:
                    handles = [Line2D([], [], linestyle='', marker='o', color=color, markersize=5,
                                      label=f'{"Untagged" if label == "Unlabeled" else label} ({frame[field].eq(label).sum()})')
                               for label, color in palettes[field].items()]
                    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    model_label = 'Rate-compressed nuCLR' if rate_compressed else 'Original nuCLR'
    if rate_matched:
        model_label = 'nuCLR · rate-matched negatives'
    fig.suptitle(f'{model_label} · one UMAP fit with n_components = 6', fontsize=21, weight='bold', y=.98)
    fig.text(.45, .953, f'{len(frame):,} CP/ACB neurons · 10 epochs · 20 s context · 50% dropout · April 8 excluded',
             ha='center', fontsize=12)
    fig.text(.055, .025,
             f'Columns show dimensions 1–2, 3–4, and 5–6 of the SAME 6D fit. Cosine distance; {settings["neighbors"]} neighbors; '
             f'min_dist {settings["min_dist"]}; seed {settings["seed"]}.\n'
             'UMAP dimensions are not ranked by variance explained. 128D neuron means; no reconstruction fine-tuning, post-hoc rate regression, or percentile filter.\n'
             'Embeddings average sampled windows with spikes; firing rate includes silent sampled windows. CCF ML retains both hemispheres without mirroring.',
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.055, right=.80, top=.91, bottom=.10, wspace=.28, hspace=.35)
    name = 'anatomy' if anatomy else 'metadata'
    fig.savefig(output/f'nuclr_umap_6d_{name}.png', dpi=160, facecolor='white')
    plt.close(fig)
