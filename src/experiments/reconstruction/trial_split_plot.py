"""Four chronological condition strips with the model's held-out trials."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def plot_trial_split(source, output):
    trials = pd.read_csv(Path(source)/'recordings/2024-12-10/trials.csv')
    conditions = ['left_reward', 'left_omission', 'right_reward', 'right_omission']
    if trials.stored_trial_index.duplicated().any() or not trials.condition.isin(conditions).all():
        raise ValueError('Expected unique trial IDs and four choice/outcome conditions.')
    if not trials.split.isin(['train', 'validation']).all():
        raise ValueError('Unexpected train/held-out assignment.')
    ids = trials.stored_trial_index.to_numpy()+1
    held = trials.split.eq('validation').to_numpy()
    blue, green = '#557FA6', '#39FF14'
    fig, ax = plt.subplots(figsize=(16, 3.6))
    fig.subplots_adjust(left=.12, right=.99, bottom=.20, top=.72)
    for row, condition in enumerate(conditions):
        selected = ids[trials.condition.eq(condition)]
        ax.broken_barh([(trial-.5, 1.) for trial in selected], (row-.31, .62),
                       facecolors=blue, edgecolors='none', zorder=1)
    ax.vlines(ids[held], -.4, 3.4, color=green, linewidth=1.1, zorder=2)
    ax.set(xlim=(.5, ids.max()+.5), ylim=(3.45, -.45), xlabel='Trial · chronological')
    ax.set_yticks(range(4), labels=['Left reward', 'Left omission', 'Right reward', 'Right omission'])
    ax.set_xticks([1, 100, 200, 300, 400, 500, int(ids.max())])
    ax.tick_params(axis='y', length=0, pad=12, labelsize=12)
    ax.tick_params(axis='x', labelsize=11)
    for name in ['top', 'left', 'right']:
        ax.spines[name].set_visible(False)
    ax.spines['bottom'].set_color('#999999')
    ax.legend(handles=[Patch(facecolor=blue, label='Trial belongs to this condition'),
                       Patch(facecolor=green, label=f'Held-out trial ({held.sum()})')],
              loc='lower center', bbox_to_anchor=(.5, 1.05), ncol=2, frameon=False, fontsize=11)
    fig.suptitle('December 10 · Training and held-out trials', y=.97, fontsize=17)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, transparent=True)
    plt.close(fig)
    print(f'{len(ids)} included trials: {(~held).sum()} training, {held.sum()} held out; '
          f'{ids.max()-len(ids)} unused original trial positions remain empty.')
    print(output.resolve())
