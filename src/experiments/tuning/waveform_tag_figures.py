"""Per-mouse model comparisons and held-out D1 score distributions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

from src.experiments.tuning.waveform_tag_cohort import MICE


INK, AXIS = '#223648', '#46596a'
VIOLET, GREEN = '#684893', '#589875'
TAGS = {'D1': '#d17b31', 'D2': '#347eb8'}


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#d6dfe5', linewidth=.65)
    ax.axhline(.5, color=AXIS, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.set_ylim(-.025, 1.025)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.tick_params(direction='out', length=3, color=AXIS, pad=5)


def key(fig, entries, reference):
    handles = [Line2D([], [], ls='none', marker=mark, color=color, ms=8, mew=0, label=name)
               for name, color, mark in entries]
    handles.append(Line2D([], [], color=AXIS, lw=1.1, ls=(0, (4, 3)), label=reference))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .995),
               ncol=len(handles), frameon=False, handletextpad=.45)


def performance(metrics, path):
    primary = metrics[metrics.model == 'waveform'].set_index('mouse').loc[MICE]
    control = metrics[metrics.model == 'coordinates'].set_index('mouse').loc[MICE]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25), sharey=True)
    fig.subplots_adjust(left=.065, right=.99, bottom=.20, top=.765, wspace=.115)
    key(fig, [('Waveform', VIOLET, 'o'), ('Coordinates', GREEN, 'D')], 'Chance')
    labels = MICE + ['Mouse\nmean']
    x = np.arange(len(labels))
    for ax, metric, title in zip(axes, ['auc', 'ba'], ['AUROC', 'Balanced accuracy at 0.5']):
        style(ax)
        ax.axvspan(3.55, 4.50, color='#f3f5f8', zorder=-1)
        wave = np.r_[primary[metric], primary[metric].mean()]
        xyz = np.r_[control[metric], control[metric].mean()]
        ax.plot([x - .14, x + .14], [wave, xyz], lw=1.25, color='#a6b3bc', zorder=2)
        for offset, values, color, marker in [(-.14, wave, VIOLET, 'o'), (.14, xyz, GREEN, 'D')]:
            ax.scatter(x + offset, values, s=76, marker=marker, lw=0, color=color, alpha=.86, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_xlim(-.5, 4.5)
        ax.set_title(title, pad=9)
    fig.supxlabel('Held-out mouse', y=.01, fontsize=11)
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)


def distribution(predictions, path):
    data = predictions[predictions.model == 'waveform']
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    fig.subplots_adjust(left=.096, right=.99, bottom=.2, top=.80)
    key(fig, [(tag + ' tag', color, 'o') for tag, color in TAGS.items()], 'Decision threshold')
    style(ax)
    rng = np.random.default_rng(124)
    labels = []
    for i, mouse in enumerate(MICE):
        g = data[data.animal == mouse]
        labels.append(f'{mouse}\n{(g.label == "D1").sum()} D1 · {(g.label == "D2").sum()} D2')
        for tag, offset in [('D1', -.175), ('D2', .175)]:
            vals = g.loc[g.label == tag, 'probability_d1'].to_numpy()
            center = i + offset
            ax.scatter(center + rng.uniform(-.115, .115, len(vals)), vals, color=TAGS[tag],
                       s=31, lw=0, alpha=.70, zorder=3)
            ax.hlines(np.median(vals), center - .135, center + .135, color=INK, lw=1.8, zorder=4)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, linespacing=1.5)
    ax.set(xlim=(-.5, 3.5), ylabel='Waveform classifier score for D1', xlabel='Held-out mouse')
    ax.set_title('Held-out unit scores and tag medians', pad=9)
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)


def draw(metrics, predictions, folder):
    font = 'Segoe UI' if any(f.name == 'Segoe UI' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
    with plt.rc_context({'font.family': font, 'font.size': 11, 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'axes.edgecolor': AXIS, 'axes.spines.right': False,
                         'axes.spines.top': False, 'axes.titleweight': 'normal'}):
        performance(metrics, folder / 'mouse-performance.png')
        distribution(predictions, folder / 'held-out-scores.png')
    return font
