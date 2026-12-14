"""Presentation diagram of the fitted behavior GLM, using illustrative curves."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from src.experiments.tuning.trial_event_glm import temporal_basis


def draw(output):
    fig = plt.figure(figsize=(15, 6.7), facecolor='white')
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set(xlim=(0, 15), ylim=(0, 6.7))
    canvas.axis('off')
    ink, muted = '#203047', '#596A7C'
    def box(x, y, width, height, color):
        canvas.add_patch(FancyBboxPatch((x, y), width, height,
                         boxstyle='round,pad=0.02,rounding_size=0.16',
                         facecolor=color, edgecolor='none'))
    def label(x, y, value, size=14, weight='normal', color=ink, ha='center'):
        canvas.text(x, y, value, fontsize=size, fontweight=weight,
                    color=color, ha=ha, va='center')
    def arrow(start, end):
        canvas.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
                         mutation_scale=18, linewidth=2, color=muted))

    label(7.5, 6.2, 'Behavior GLM', 26, 'bold')
    label(7.5, 5.72, 'One fitted model per neuron', 15, color=muted)

    box(.45, 2.65, 2.65, 2.55, '#EAF2FB')
    label(1.775, 4.82, 'Event times', 17, 'bold')
    for y, event in zip([4.25, 3.84, 3.43, 3.02],
                        ['Go cue', 'Lick-bout onset', 'Lick-bout offset', 'Outcome']):
        label(1.775, y, event, 15)
    arrow((3.16, 3.95), (3.75, 3.95))

    box(3.85, 2.65, 3.65, 2.55, '#F1EEFA')
    label(5.675, 4.82, '5 temporal basis functions', 16, 'bold')
    plot = fig.add_axes([4.12/15, 3.22/6.7, 3.11/15, 1.15/6.7])
    t = np.linspace(-.5, 3, 400)
    basis = temporal_basis(t, -.5, 3., 5)
    for index, color in enumerate(['#355C9B', '#8172B3', '#CA6C9C', '#DB9B38', '#399C91']):
        plot.plot(t, basis[:, index], color=color, linewidth=2.5)
    plot.set(xlim=(-.5, 3), ylim=(0, 1.05))
    plot.set_xticks([-.5, 0, 3], labels=['−0.5', '0', '+3 s'])
    plot.set_yticks([])
    plot.patch.set_alpha(0)
    for spine in ['top', 'right', 'left']:
        plot.spines[spine].set_visible(False)
    plot.spines['bottom'].set_color('#B7B1C8')
    plot.tick_params(axis='x', labelsize=11, length=0, pad=5)
    label(5.675, 2.9, 'Per event × choice/outcome', 13, color=muted)

    arrow((7.57, 3.95), (8.48, 3.95))
    label(8.03, 4.47, 'Learned\nweights', 12, color=muted)
    box(8.58, 3.25, 1.7, 1.4, '#FFF0DB')
    label(9.43, 4.03, 'Weighted', 15, 'bold')
    label(9.43, 3.66, 'sum', 15, 'bold')
    arrow((10.35, 3.95), (11.33, 3.95))
    label(10.83, 4.36, 'exp(·)', 15, 'bold')

    box(11.43, 2.65, 3.12, 2.55, '#E8F5EF')
    label(12.99, 4.82, 'Predicted spikes', 17, 'bold')
    prediction = fig.add_axes([11.69/15, 3.22/6.7, 2.59/15, 1.1/6.7])
    bins = -.45+.1*np.arange(35)
    curve = .12+.9*np.exp(-((bins-.2)/.25)**2)+.38*np.exp(-((bins-1.3)/.65)**2)
    prediction.step(bins, curve, where='mid', color='#248465', linewidth=2)
    prediction.fill_between(bins, curve, step='mid', color='#248465', alpha=.16)
    prediction.set(xlim=(-.5, 3), ylim=(0, 1.2))
    prediction.set_xticks([-.5, 0, 3], labels=['−0.5', '0', '+3 s'])
    prediction.set_yticks([])
    prediction.patch.set_alpha(0)
    for spine in ['top', 'right', 'left']:
        prediction.spines[spine].set_visible(False)
    prediction.spines['bottom'].set_color('#A3C7B8')
    prediction.tick_params(axis='x', labelsize=11, length=0, pad=5)
    label(12.99, 2.9, '35 bins · 100 ms each', 13, color=muted)

    box(.45, 1.05, 7.05, 1.15, '#F2F4F7')
    label(.75, 1.85, 'Other predictors', 15, 'bold', ha='left')
    label(.75, 1.44, 'Licking & running  ·  Baseline firing  ·  Task history & probabilities', 12, ha='left')
    label(.75, 1.14, 'Recording time + interactions with onset/offset kernels', 12, ha='left')
    canvas.plot([7.57, 9.43], [1.62, 1.62], color=muted, linewidth=2)
    arrow((9.43, 1.62), (9.43, 3.17))
    label(11.93, 1.58, 'Fit to training spike counts\nPoisson loss + ridge penalty', 14)
    label(14.55, .38, 'Schematic · illustrative prediction', 10, color=muted, ha='right')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor='white')
    plt.close(fig)
    print(output.resolve())
