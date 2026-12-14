"""Population-normalized distributions across pre-existing neuron communities."""
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    parent = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(cfg.unit_filters) != OmegaConf.to_container(parent.unit_filters):
        raise ValueError('Source and current unit filters differ')
    units = pd.read_csv(resolve(parent.source)/'units.csv')
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('Source units fail current shared eligibility')
    coordinates = pd.read_csv(source/'epoch_coordinates.csv')
    chosen = coordinates[coordinates.epoch.eq(cfg.epoch)].sort_values('unit_index')
    units = units.sort_values('unit_index').reset_index(drop=True)
    if len(chosen) != len(units) or chosen.unit_index.duplicated().any():
        raise ValueError('The requested epoch must have exactly one assignment per unit')
    np.testing.assert_array_equal(chosen.global_unit_id, units.global_unit_id)
    np.testing.assert_array_equal(chosen.unit_index, units.unit_index)
    units['group'] = chosen.matched_cluster.to_numpy()
    if not units.label.isin(['D1', 'D2', 'Unlabeled']).all():
        raise ValueError('Unexpected cell-type labels')
    units['cell_type'] = units.label.replace({'Unlabeled': 'Untagged'})
    units['region_cell_type'] = units.brain_region+'–'+units.cell_type
    groups = np.sort(units.group.unique())
    panels = [('brain_region', ['CP', 'ACB'], 'Region'),
        ('cell_type', ['D1', 'D2', 'Untagged'], 'Cell type'),
        ('region_cell_type', ['CP–D1', 'CP–D2', 'ACB–D1', 'ACB–D2'], 'Region × cell type')]
    tables, records = [], []
    for field, categories, title in panels:
        counts = pd.crosstab(units.group, units[field]).reindex(index=groups, columns=categories, fill_value=0)
        totals = counts.sum(axis=0)
        if (totals == 0).any():
            raise ValueError(f'Cannot display an absent population: {totals[totals == 0].index.tolist()}')
        percentages = counts.div(totals, axis=1)*100
        np.testing.assert_allclose(percentages.sum(axis=0), 100)
        tables.append((counts, percentages, totals))
        for group in groups:
            for category in categories:
                records.append(dict(epoch=cfg.epoch, group=int(group), comparison=title,
                    population=category, count=int(counts.loc[group, category]),
                    population_total=int(totals[category]),
                    percent_of_population=float(percentages.loc[group, category])))
    cfg.resolved = dict(units=len(units), group_column='matched_cluster',
        normalization='Each population column sums to 100%; cell text gives percent and unit count',
        interaction='Descriptive region by cell-type categories; no interaction test',
        source_assignment_sha256=hashlib.sha256((source/'epoch_coordinates.csv').read_bytes()).hexdigest(),
        source_fingerprint=parent.resolved.source_fingerprint)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output/'config.yaml')
    pd.DataFrame(records).to_csv(output/'population_distribution.csv', index=False)
    plt.rcParams.update({'font.size': 10, 'figure.dpi': 140, 'savefig.dpi': 180})
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 6.5), sharey=True,
        gridspec_kw={'width_ratios': [2, 3, 4]})
    maximum = np.ceil(max(t[1].to_numpy().max() for t in tables)/5)*5
    norm = Normalize(0, maximum)
    header_colors = {'CP': '#318b80', 'ACB': '#a15c9c', 'D1': '#d97920',
        'D2': '#3979b9', 'Untagged': '#777777'}
    for axis, (_, categories, title), (counts, percentages, totals) in zip(axes, panels, tables):
        mesh = axis.imshow(percentages.to_numpy(), cmap='Greys', norm=norm, aspect='auto')
        axis.set_xticks(np.arange(len(categories)), [f'{name}\n(n={totals[name]})' for name in categories])
        axis.xaxis.tick_top()
        axis.tick_params(axis='both', which='both', length=0, pad=7)
        axis.set_title(title, fontsize=12, pad=44)
        for label, category in zip(axis.get_xticklabels(), categories):
            label.set_color(header_colors.get(category.split('–')[-1], '#333333'))
        for row in range(len(groups)):
            for column in range(len(categories)):
                value = percentages.iloc[row, column]
                axis.text(column, row, f'{value:.0f}%\nn={counts.iloc[row, column]}',
                    ha='center', va='center', fontsize=9, linespacing=1.15,
                    color='white' if norm(value) > .58 else '#333333')
        axis.set_xticks(np.arange(len(categories)+1)-.5, minor=True)
        axis.set_yticks(np.arange(len(groups)+1)-.5, minor=True)
        axis.grid(which='minor', color='white', linewidth=1.4)
        for spine in axis.spines.values():
            spine.set_visible(False)
    sizes = units.groupby('group').size()
    axes[0].set_yticks(np.arange(len(groups)), [f'{group}  (n={sizes[group]})' for group in groups])
    axes[0].set_ylabel('Group', labelpad=10)
    palette = plt.get_cmap('tab10').colors
    for label, group in zip(axes[0].get_yticklabels(), groups):
        label.set_color(palette[(group-1) % 10])
    fig.suptitle(f'Epoch {cfg.epoch} · population distributions across groups', fontsize=14, y=.98)
    fig.subplots_adjust(left=.13, right=.91, bottom=.03, top=.80, wspace=.13)
    color_axis = fig.add_axes([.93, .19, .015, .46])
    fig.colorbar(mesh, cax=color_axis, label='Population in group (%)')
    fig.savefig(output/'cluster_population_distribution.png', bbox_inches='tight')
    plt.close(fig)
    print(pd.DataFrame(records).to_string(index=False), flush=True)
    print(f'Saved {output}/cluster_population_distribution.png', flush=True)
