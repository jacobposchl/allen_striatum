"""Descriptive cell-type distributions using the existing overlapping behavioral groups."""
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask


FACTORS = ['Licking', 'Latency', 'Choice', 'Outcome', 'Response']
LABELS = ['Licking', 'Response latency', 'Left / right choice', 'Reward / omission', 'Response / no response']
COLORS = {'D1': '#e18a32', 'D2': '#417eae'}
TYPES = [('CP', 'D1'), ('CP', 'D2'), ('ACB', 'D1'), ('ACB', 'D2')]


def draw(counts, output):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True, layout='constrained')
    y = np.arange(len(FACTORS))
    maximum = max(40, counts.percent.max()+16)
    for ax, region in zip(axes, ['CP', 'ACB']):
        for offset, label in [(-.18, 'D1'), (.18, 'D2')]:
            part = counts[counts.ccf_acronym.eq(region) & counts.label.eq(label)].set_index('factor').loc[FACTORS]
            ax.barh(y+offset, part.percent, height=.31, color=COLORS[label], label=label, zorder=2)
            for position, row in zip(y+offset, part.itertuples()):
                ax.text(row.percent+1, position, f'{row.associated}/{row.tested}', va='center', fontsize=9)
        ax.set(title=region, xlim=(0, maximum), xlabel='Neurons with association (%)',
               yticks=y, yticklabels=LABELS, xticks=np.arange(0, maximum, 10))
        ax.grid(axis='x', alpha=.15, zorder=0)
        ax.legend(frameon=False, loc='upper right', ncol=2)
    axes[0].invert_yaxis()
    fig.savefig(output/'cell_type_association_prevalence.png', dpi=210, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
    totals = counts.groupby('factor').associated.sum().reindex(FACTORS).to_numpy()
    left = np.zeros(len(FACTORS))
    handles = []
    for region, label in TYPES:
        selected = counts[counts.ccf_acronym.eq(region) & counts.label.eq(label)].set_index('factor').loc[FACTORS]
        n = selected.associated.to_numpy()
        percentage = 100*n/np.maximum(totals, 1)
        hatch = '///' if region == 'ACB' else None
        ax.barh(y, percentage, left=left, color=COLORS[label], hatch=hatch,
                edgecolor='white', linewidth=.9, height=.63)
        for position, start, width, count in zip(y, left, percentage, n):
            if count:
                ax.text(start+width/2, position, str(count), ha='center', va='center', color='black', fontsize=10,
                        bbox=dict(facecolor=COLORS[label], edgecolor='none', pad=.4))
        left += percentage
        handles.append(Patch(facecolor=COLORS[label], hatch=hatch, edgecolor='white', label=f'{region}-{label}'))
    ax.set(yticks=y, yticklabels=[f'{name} (n={n})' for name, n in zip(LABELS, totals)], xlim=(0, 100),
           xlabel='Composition of tagged neurons in group (%)')
    ax.invert_yaxis()
    ax.legend(handles=handles, frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(.5, 1.01))
    fig.savefig(output/'tagged_group_composition.png', dpi=210, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def run(source):
    source = resolve(source)
    cfg = OmegaConf.load(source/'config.yaml')
    filters = load_unit_filters()
    if OmegaConf.to_container(cfg.unit_filters) != filters:
        raise ValueError('Cached behavioral groups use different unit filters')
    units = pd.read_csv(resolve(cfg.source)/'units.csv')
    if not unit_filter_mask(units, filters).all():
        raise ValueError('Source neurons fail shared eligibility')
    tests = pd.read_csv(source/'factor_tests.csv')
    profiles = pd.read_csv(source/'neuron_profiles.csv')
    np.testing.assert_array_equal(np.sort(units.unit_index), np.sort(profiles.unit_index))
    tagged = tests[tests.label.isin(['D1', 'D2']) & tests.factor.isin(FACTORS)].copy()
    if tagged.duplicated(['unit_index', 'factor']).any():
        raise ValueError('Duplicated neuron/factor assignments')
    tagged['tested'] = tagged.q.notna()
    if (tagged.validated_association & ~tagged.tested).any():
        raise ValueError('An accepted association is missing a test')
    rows = []
    for factor in FACTORS:
        for region, label in TYPES:
            part = tagged[tagged.factor.eq(factor) & tagged.ccf_acronym.eq(region) & tagged.label.eq(label)]
            n, denominator = int(part.validated_association.sum()), int(part.tested.sum())
            rows.append(dict(factor=factor, ccf_acronym=region, label=label, associated=n, tested=denominator,
                percent=100*n/denominator if denominator else np.nan,
                associated_animals=part.loc[part.validated_association, 'animal'].nunique(),
                tested_animals=part.loc[part.tested, 'animal'].nunique()))
    counts = pd.DataFrame(rows)
    output = source/'cell_type_distributions'
    output.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output/'group_counts.csv', index=False)
    animal = tagged.groupby(['animal', 'ccf_acronym', 'label', 'factor']).agg(
        associated=('validated_association', 'sum'), tested=('tested', 'sum')).reset_index()
    animal['percent'] = 100*animal.associated/animal.tested.replace(0, np.nan)
    animal.to_csv(output/'animal_counts.csv', index=False)
    resolved = dict(source=str(source), unit_filters=filters, model_sha256=cfg.resolved.model_sha256,
        input_sha256={name: hashlib.sha256((source/name).read_bytes()).hexdigest()
                      for name in ['factor_tests.csv', 'neuron_profiles.csv']},
        groups='Existing overlapping factor associations; q <= 0.05, unique held-out gain > 0, full-model held-out R2 > 0',
        prevalence='Associated / successfully tested neurons within region and cell type; denominator is factor-specific',
        composition='Fraction of associated tagged neurons belonging to each region/cell-type combination; untagged neurons excluded',
        interpretation='Pooled descriptive distributions, not an animal-adjusted test of region or cell-type differences')
    OmegaConf.save(OmegaConf.create(resolved), output/'config.yaml')
    draw(counts, output)
    print(counts.to_string(index=False))
