"""Session counts from source unit tables, with the resolved shared QC filters."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters


def collect_counts(cfg):
    rows, identities = [], set()
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, units = selected_units(recording, regions=cfg.regions,
                                      unit_filters=cfg.unit_filters)
            unexpected = set(units.label) - {'D1', 'D2', 'Unlabeled'}
            if unexpected:
                raise ValueError(f'Cannot assign other tagged types to untagged: {unexpected}')
            current = set(units.global_unit_id)
            if identities & current:
                raise ValueError(f'Repeated eligible unit identities in {path.name}')
            identities.update(current)
            counts = units.label.value_counts()
            rows.append(dict(animal=str(recording.info['animal']),
                             session=str(recording.info['session']),
                             D1=int(counts.get('D1', 0)), D2=int(counts.get('D2', 0)),
                             Untagged=int(counts.get('Unlabeled', 0))))
    if not rows:
        raise ValueError(f'No recordings found in {cfg.recording_root}')
    # A session can contain multiple recording files; it still gets one bar.
    counts = pd.DataFrame(rows).groupby(['animal', 'session'], as_index=False, sort=True).sum()
    counts['total'] = counts[['D1', 'D2', 'Untagged']].sum(axis=1)
    if counts.total.sum() != len(identities):
        raise ValueError('Session counts do not match the eligible unit inventory')
    return counts


def draw_counts(counts, cfg, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    groups = list(counts.groupby('animal', sort=False))
    x = np.arange(len(counts), dtype=float)
    for group_index, (_, part) in enumerate(groups):
        x[part.index] += .65 * group_index
    fig, ax = plt.subplots(figsize=(cfg.figure.width, cfg.figure.height))
    fig.subplots_adjust(left=.065, right=.992, bottom=.22, top=.81)
    bottom = np.zeros(len(counts))
    for label in ['D1', 'D2', 'Untagged']:
        values = counts[label].to_numpy()
        ax.bar(x, values, bottom=bottom, width=.79, color=cfg.colors[label],
               linewidth=0, label=label, zorder=3)
        bottom += values
    for center, total in zip(x, counts.total):
        ax.annotate(str(total), (center, total), xytext=(0, 4),
                    textcoords='offset points', ha='center', va='bottom',
                    fontsize=10, color='#42464c')
    for i, (animal, part) in enumerate(groups):
        positions = x[part.index]
        ax.text(positions.mean(), 1.045, animal, transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=12)
        if i:
            boundary = (positions[0] + x[part.index[0] - 1]) / 2
            ax.axvline(boundary, color='#e4e6e9', linewidth=.8, zorder=1)
    dates = pd.to_datetime(counts.session.str[:10])
    labels = dates.dt.strftime('%Y-%m-%d').tolist()
    if counts.assign(date=dates).duplicated(['animal', 'date']).any():
        labels = counts.session.str.replace('_', '\n', regex=False).tolist()
    ax.set_xticks(x, labels, rotation=40, ha='right', fontsize=10)
    ax.set_ylabel('Units', fontsize=12)
    ax.set_xlim(x[0] - .65, x[-1] + .65)
    ax.set_ylim(0, max(10, float(counts.total.max()) * 1.12))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.grid(True, color='#eceef0', linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', length=0, pad=7, colors='#42464c')
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#c9cdd2')
    fig.legend(*ax.get_legend_handles_labels(), loc='upper right',
               bbox_to_anchor=(.995, .995), ncol=3, frameon=False,
               handlelength=1.15, handletextpad=.45, columnspacing=1.5)
    fig.savefig(path, dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def run(cfg):
    require_compute()
    cfg.unit_filters = load_unit_filters(cfg.get('unit_filters'))
    counts = collect_counts(cfg)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output / 'session_unit_counts.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    draw_counts(counts, cfg, output / 'session_unit_counts.png')
    print(counts.to_string(index=False))
    print(f'Saved {output / "session_unit_counts.png"}')
