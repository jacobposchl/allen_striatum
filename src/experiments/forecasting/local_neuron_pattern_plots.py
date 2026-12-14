"""Show fixed neuron groups across the recording and on individual similar trials."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from src.experiments.forecasting.local_neuron_patterns import cohesion


def plot_results(table, units, matrices, rates, selected, output):
    times = table.goCue_start_time.to_numpy()/60
    colors = ['#277c8e', '#b56d26', '#7853a6']
    fig, axes = plt.subplots(len(selected), 1, figsize=(14, 3.1*len(selected)), sharex=True, squeeze=False)
    for candidate, color, ax in zip(selected, colors, axes[:, 0]):
        mask, phase = candidate['membership'], candidate['phase_index']
        neighbors, record = candidate['neighbors'], candidate['record']
        score = cohesion(matrices[:, phase], mask)[0][0]
        ax.plot(times, score, color=color, lw=.75, alpha=.6)
        ax.scatter(times, score, s=9, color=color, alpha=.45)
        ax.scatter(times[neighbors], score[neighbors], s=65, color=color, edgecolor='black', zorder=4,
                   label='Six selected dynamically similar trials')
        strong = score >= np.quantile(score, .9)
        ax.scatter(times[strong], np.full(strong.sum(), 1.015), marker='|', color=color,
                   transform=ax.get_xaxis_transform(), clip_on=False, label='Strongest 10% for this fixed group')
        ax.axvspan(max(0, record['anchor_min']-10), min(times.max(), record['anchor_min']+10), color=color, alpha=.06)
        ax.axhline(0, color='gray', lw=.7)
        ax.set_title(f"{candidate['name']}: {mask.sum()} neurons · {('−1 to 0', '0 to +1')[phase]} s from cue · anchor {record['anchor_min']:.1f} min", loc='left', pad=16)
        ax.set_ylabel('Group cohesion\n(between − within distance)')
        ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(loc='upper right', fontsize=8)
    axes[-1, 0].set_xlabel('Recording time (min)')
    axes[-1, 0].set_xlim(0, 76)
    fig.suptitle('December 10: local neuron groups can strengthen, weaken, and return', fontsize=16)
    fig.text(.5, .005, 'All 523 valid trials; fixed membership per row. Examples selected on these data; strongest 10% is a display threshold, not a significance test.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .025, 1, .96))
    fig.savefig(output/'local_groups_across_session.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(len(selected), 1, figsize=(14, 8), sharex=True, squeeze=False)
    edges = np.r_[times[0]-(times[1]-times[0])/2, (times[1:]+times[:-1])/2,
                  times[-1]+(times[-1]-times[-2])/2]
    for candidate, color, ax in zip(selected, colors, axes[:, 0]):
        mask, phase = candidate['membership'], candidate['phase_index']
        counts = rates[:, phase, mask].T
        im = ax.pcolormesh(edges, np.arange(mask.sum()+1)-.5, np.log1p(counts),
                           cmap='viridis', vmin=0, vmax=np.log1p(50), shading='flat', rasterized=True)
        ax.invert_yaxis()
        ax.set_ylabel('Group neuron')
        ax.set_title(f"{candidate['name']}: {mask.sum()} neurons · one second {('before', 'after')[phase]} cue", loc='left')
        ax.scatter(times[candidate['neighbors']], np.full(6, 1.015), marker='v', color=color,
                   transform=ax.get_xaxis_transform(), clip_on=False, s=30)
    axes[-1, 0].set(xlabel='Recording time (min)', xlim=(0, 76))
    fig.suptitle('Actual spiking of each fixed neuron group across all trials', fontsize=16)
    fig.subplots_adjust(left=.07, right=.87, bottom=.10, top=.90, hspace=.50)
    cax = fig.add_axes([.90, .20, .015, .58])
    cb = fig.colorbar(im, cax=cax, ticks=np.log1p([0, 1, 5, 10, 25, 50]), extend='max')
    cb.ax.set_yticklabels(['0', '1', '5', '10', '25', '50'])
    cb.set_label('Spikes in the one-second window (log color scale)')
    fig.text(.5, .02, 'One column per trial, extended halfway to neighboring cue times; gaps are not continuous spike measurements. Triangles mark selected trials.', ha='center', fontsize=9)
    fig.savefig(output/'local_group_spiking_across_session.png', dpi=180)
    plt.close(fig)

    for candidate, color in zip(selected, colors):
        mask, phase = candidate['membership'], candidate['phase_index']
        neighbors = candidate['neighbors']
        neighbors = neighbors[np.argsort(times[neighbors])]
        n = int(mask.sum())
        near = matrices[neighbors, phase].mean(0)
        members = np.flatnonzero(mask)
        order = leaves_list(linkage(squareform(near[np.ix_(members, members)], checks=False), method='average'))
        members = members[order]
        others = np.flatnonzero(~mask)
        # Nearby comparison neurons make the displayed cluster boundary conservative.
        others = others[np.argsort(near[np.ix_(others, members)].mean(1))[:n]]
        display = np.r_[members, others]
        score = cohesion(matrices[:, phase], mask)[0][0]
        fig = plt.figure(figsize=(14, 10))
        grid = fig.add_gridspec(4, 6, height_ratios=[1.1, 1.65, 1.65, 1.4], hspace=.6, wspace=.7)
        ax = fig.add_subplot(grid[0, :])
        ax.plot(times, score, color=color, lw=.7, alpha=.65)
        ax.scatter(times[neighbors], score[neighbors], s=55, color=color, edgecolor='black', zorder=4)
        ax.set(xlim=(0, 76), xlabel='Recording time (min)', ylabel='Group cohesion')
        ax.grid(alpha=.15)
        vmax = np.quantile(matrices[neighbors, phase][:, display][:, :, display], .98)
        for j, trial in enumerate(neighbors):
            ax = fig.add_subplot(grid[1+j//3, 2*(j%3):2*(j%3)+2])
            image = ax.imshow(matrices[trial, phase][np.ix_(display, display)], vmin=0, vmax=vmax,
                              cmap='magma', interpolation='nearest')
            ax.axhline(n-.5, color='#57c9cf', lw=1)
            ax.axvline(n-.5, color='#57c9cf', lw=1)
            ax.set_xticks([n/2-.5, 1.5*n-.5], ['Group', 'Comparison'], fontsize=8)
            ax.set_yticks([n/2-.5, 1.5*n-.5], ['Group', 'Comparison'], fontsize=8)
            choice = 'L' if table.choice.iloc[trial] == 0 else 'R'
            reward = 'reward' if table.reward.iloc[trial] else 'omission'
            active = (rates[trial, phase, mask] > 0).mean()
            ax.set_title(f'Trial {int(table.stored_trial_index.iloc[trial])} · {times[trial]:.2f} min\n{choice}, {reward} · {active:.0%} group units active', fontsize=10)
        ax = fig.add_subplot(grid[3, :])
        values = rates[neighbors, phase][:, members].T
        rate_image = ax.imshow(np.log1p(values), aspect='auto', cmap='viridis', interpolation='nearest')
        ax.set_xticks(np.arange(6), [f'{t:.2f}' for t in times[neighbors]])
        ax.set(xlabel='Selected trial cue time (min)', ylabel='Group neurons', title='Spiking of the same group on the six selected trials')
        cax = fig.add_axes([.92, .38, .012, .32])
        fig.colorbar(image, cax=cax, label='Neuron embedding cosine distance')
        cax = fig.add_axes([.92, .11, .012, .13])
        fig.colorbar(rate_image, cax=cax, label='log(1 + Hz)')
        fig.subplots_adjust(left=.08, right=.88, top=.90, bottom=.10)
        fig.suptitle(f"Example {candidate['name']}: {n} neurons across six similar dynamic states\n{('One second before', 'One second after')[phase]} the cue · December 10", fontsize=16)
        fig.text(.5, .025, f'Same neuron order and distance scale in all six matrices. Zoom: {n} group + {n} comparison units; cohesion uses all {len(units)} units.\nTrials and group selected together for exploration; adjacent trials are allowed.', ha='center', fontsize=9)
        fig.savefig(output/f"example_{candidate['name']}_trial_matrices.png", dpi=180)
        plt.close(fig)
