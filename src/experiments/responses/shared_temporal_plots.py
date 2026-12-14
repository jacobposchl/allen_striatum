"""Temporal modes, predictive validation, label summaries, and masked-trial examples."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d


COLORS = {'D1': '#d17b31', 'D2': '#347eb8', 'Unlabeled': '#8b8b8b'}


def draw_results(units, model, rank, curve, examples, times, cfg, output):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout='constrained')
    if rank:
        limit = np.percentile(abs(model['basis'][:rank]), 98)
        im = axes[0, 0].imshow(model['basis'][:rank], aspect='auto', cmap='RdBu_r',
            vmin=-limit, vmax=limit, extent=[cfg.window_s[0], cfg.window_s[1], rank+.5, .5])
        axes[0, 0].set(yticks=np.arange(1, rank+1), ylabel='Temporal component',
                       xlabel='Time from go cue (s)', title='Shared temporal shapes')
        axes[0, 0].axvline(0, color='#333333', ls='--', lw=.8)
        fig.colorbar(im, ax=axes[0, 0], label='Relative shape', shrink=.85)
    else:
        axes[0, 0].text(.5, .5, 'Constant-rate model selected', ha='center')
        axes[0, 0].set_axis_off()
    best_curve = curve.loc[curve.groupby('rank').model_mse.idxmin()].sort_values('rank')
    baseline = float(curve.loc[curve['rank'].eq(0), 'model_mse'].iloc[0])
    axes[0, 1].plot(best_curve['rank'], 100*(1-best_curve.model_mse/baseline), 'o-', color='#555555', ms=4)
    axes[0, 1].axvline(rank, color='#76538e', ls='--', lw=1)
    axes[0, 1].set(xlabel='Number of temporal components', ylabel='Masked-bin MSE reduction (%)',
                   title=f'Validation · selected rank {rank}', xticks=cfg.ranks)
    axes[0, 1].grid(axis='y', alpha=.15)
    if rank >= 2:
        for label in ['Unlabeled', 'D1', 'D2']:
            part = units.loc[units.label.eq(label)]
            axes[1, 0].scatter(part.component_1_mean_scaled, part.component_2_mean_scaled,
                s=15 if label == 'Unlabeled' else 25, alpha=.4 if label == 'Unlabeled' else .8,
                color=COLORS[label], linewidth=0, label=f'{"Untagged" if label == "Unlabeled" else label} ({len(part)})')
        axes[1, 0].set(xlabel='Mean component 1 weight (noise-scaled)',
                       ylabel='Mean component 2 weight (noise-scaled)', title='One point per unit')
        axes[1, 0].legend(frameon=False, fontsize=9)
        axes[1, 0].axhline(0, color='#dddddd', lw=.8, zorder=0)
        axes[1, 0].axvline(0, color='#dddddd', lw=.8, zorder=0)
    else:
        axes[1, 0].set_axis_off()
    show = min(rank, 6)
    for offset, label in enumerate(['D1', 'D2', 'Unlabeled']):
        part = units.loc[units.label.eq(label)]
        medians, low, high = [], [], []
        for r in range(show):
            values = part[f'component_{r+1}_sd_hz']/part.noise_scale_hz
            q = np.percentile(values, [25, 50, 75])
            low.append(q[1]-q[0]); medians.append(q[1]); high.append(q[2]-q[1])
        axes[1, 1].errorbar(np.arange(1, show+1)+(offset-1)*.17, medians,
            yerr=[low, high], fmt='o', ms=4, capsize=3, color=COLORS[label],
            label='Untagged' if label == 'Unlabeled' else label)
    axes[1, 1].set(xlabel='Temporal component', ylabel='Trial-weight SD (noise-scaled)',
                   title='Trial variability · median and IQR', xticks=np.arange(1, show+1), ylim=(0, None))
    axes[1, 1].legend(frameon=False, fontsize=9)
    axes[1, 1].grid(axis='y', alpha=.15)
    fig.savefig(output/'shared_temporal_factors.png', dpi=180)
    plt.close(fig)

    if rank:
        columns = min(3, rank)
        rows = int(np.ceil(rank/columns))
        fig, axes = plt.subplots(rows, columns, figsize=(3*columns, 2.1*rows),
                                 squeeze=False, sharex=True, sharey=True, layout='constrained')
        for r, ax in enumerate(axes.flat):
            if r >= rank:
                ax.set_axis_off(); continue
            ax.plot(times, model['basis'][r], color='#5d5475', lw=1.8)
            ax.axhline(0, color='#dddddd', lw=.8)
            ax.axvline(0, color='#999999', lw=.8, ls='--')
            ax.set_title(f'Component {r+1}', loc='left', fontsize=11)
            if r//columns == rows-1:
                ax.set_xlabel('Time from go cue (s)')
            if r % columns == 0:
                ax.set_ylabel('Relative shape')
        fig.savefig(output/'temporal_shapes.png', dpi=180)
        plt.close(fig)

    if examples:
        fig, axes = plt.subplots(3, 2, figsize=(11, 7.6), sharex=True, layout='constrained')
        for ax, item in zip(axes.flat, examples):
            # Smoothing is only for displaying the data, never for inference/scoring.
            ax.plot(times, gaussian_filter1d(item['raw'], .1/cfg.bin_size_s),
                    color='#999999', lw=1, label='Spikes, smoothed 100 ms')
            ax.plot(times, item['prediction'], color=COLORS[item['label']], lw=1.8,
                    label='Prediction from observed bins')
            indices = np.flatnonzero(item['target'])
            starts = indices[np.r_[True, np.diff(indices) > 1]]
            stops = indices[np.r_[np.diff(indices) > 1, True]]
            for start, stop in zip(starts, stops):
                ax.axvspan(times[start]-cfg.bin_size_s/2, times[stop]+cfg.bin_size_s/2,
                           color='#c9c5dc', alpha=.25, linewidth=0)
            ax.axvline(0, color='#aaaaaa', ls='--', lw=.8)
            label = 'Untagged' if item['label'] == 'Unlabeled' else item['label']
            ax.set_title(f'{label} · unit {item["unit_id"]} · trial {item["trial"]}', loc='left', fontsize=11)
            ax.set_ylabel('Firing rate (Hz)')
            ax.grid(axis='y', alpha=.12)
        axes[0, 0].legend(frameon=False, fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel('Time from go cue (s)')
        fig.savefig(output/'held_out_trial_examples.png', dpi=180)
        plt.close(fig)
