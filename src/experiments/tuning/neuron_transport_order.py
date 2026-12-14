"""Display saved transport matrices grouped by region and recorded cell-type label."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from omegaconf import OmegaConf


def run(source):
    source = Path(source)
    cfg = OmegaConf.load(source / 'config.yaml')
    output = source / 'cell_type_order'
    neurons = pd.read_csv(source / 'neuron_order.csv')
    units = pd.read_csv(Path(cfg.task_source) / 'units.csv')
    labels = units[['id', 'ccf_acronym', 'predicted_cell_type', 'label_source']].rename(
        columns={'id': 'unit_id', 'predicted_cell_type': 'cell_type'})
    neurons = neurons.merge(labels, on='unit_id', how='left', validate='one_to_one')
    np.testing.assert_array_equal(neurons.region, neurons.ccf_acronym)
    types = ['D1', 'D2', 'untagged']
    if not neurons.cell_type.isin(types).all():
        raise ValueError('Missing or unknown neuron cell-type label')
    neurons['cell_type'] = pd.Categorical(neurons.cell_type, categories=types, ordered=True)
    neurons = neurons.sort_values(['region', 'cell_type', 'unit_id']).reset_index(drop=True)
    neurons.insert(0, 'matrix_index', np.arange(len(neurons)))
    groups = neurons.groupby(['region', 'cell_type'], sort=False, observed=True).size().reset_index(name='neurons')
    stops = groups.neurons.cumsum().to_numpy()
    starts = np.r_[0, stops[:-1]]
    ticks = (starts + stops - 1) / 2
    tick_labels = [f'{r.region} · {r.cell_type if r.cell_type != "untagged" else "Untagged"} ({r.neurons})'
                   for r in groups.itertuples()]
    output.mkdir(parents=True, exist_ok=True)
    neurons.to_csv(output / 'neuron_order.csv', index=False)
    groups.to_csv(output / 'group_counts.csv', index=False)

    sources = [Path(cfg.comparison), source]
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    fig.subplots_adjust(left=.1, right=.95, bottom=.24, top=.85, wspace=.38)
    for ax, directory in zip(axes, sources):
        saved = OmegaConf.load(directory / 'config.yaml')
        if OmegaConf.to_container(saved.extraction) != OmegaConf.to_container(cfg.extraction):
            raise ValueError('Comparison matrices must use identical neurons and windows')
        metric = saved.get('metric', 'cosine')
        original = pd.read_csv(directory / 'neuron_transport_distance.csv', index_col=0)
        original.index = original.index.astype(str)
        original.columns = original.columns.astype(str)
        order = neurons.unit_id.astype(str)
        if set(original.index) != set(order) or set(original.columns) != set(order):
            raise ValueError('Matrix and neuron identities differ')
        reordered = original.loc[order, order]
        np.testing.assert_array_equal(reordered.loc[original.index, original.columns], original)
        matrix = reordered.to_numpy()
        np.testing.assert_array_equal(matrix, matrix.T)
        reordered.to_csv(output / f'{metric}_transport_distance.csv', index_label='unit_id')
        image = ax.imshow(matrix, cmap='magma', vmin=0, vmax=matrix.max(), interpolation='nearest')
        region_split = int(neurons.region.eq('ACB').sum())
        for boundary in stops[:-1]:
            width = 1.4 if boundary == region_split else .6
            ax.axhline(boundary-.5, color='white', lw=width, alpha=.9)
            ax.axvline(boundary-.5, color='white', lw=width, alpha=.9)
        ax.set(xticks=ticks, yticks=ticks, xticklabels=tick_labels, yticklabels=tick_labels,
               title=f'{metric.capitalize()}-cost optimal transport', xlabel='Neuron')
        plt.setp(ax.get_xticklabels(), rotation=48, ha='right', rotation_mode='anchor', fontsize=9)
        plt.setp(ax.get_yticklabels(), fontsize=9)
        ax.set_title(ax.get_title(), pad=40, fontsize=15)
        strip = ax.inset_axes([0, 1.02, 1, .025])
        strip.imshow(neurons.region.eq('CP').to_numpy()[None, :],
                     cmap=ListedColormap(['#334b62', '#c99419']), vmin=0, vmax=1, aspect='auto')
        for left, right, name in [(0, region_split, 'ACB'), (region_split, len(neurons), 'CP')]:
            strip.text((left+right-1)/2, 0, name, ha='center', va='center', color='white', fontsize=10)
        strip.axis('off')
        fig.colorbar(image, ax=ax, fraction=.045, pad=.025).set_label('OT distance · lower = more similar')
    fig.suptitle('Task-window neuron distances · ordered by region, then D1 / D2 / untagged', fontsize=18, y=.97)
    fig.text(.1, .025, 'Same 303 neurons and saved distances; only row/column order changes. Separate color scales.\n'
             'Recorded cell-type labels; unit ID order within each group. Task: −1 to +1 s around cue, 523 choice trials.\n'
             'L2-normalized embeddings; silent windows retained; 64 weighted states per neuron.', fontsize=11)
    target = output / 'cosine_vs_euclidean_by_cell_type.png'
    fig.savefig(target, dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(groups.to_string(index=False))
    print(f'Saved {target}')
