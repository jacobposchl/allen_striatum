"""Lag and trial-phase views of neural recurrence and behavioral event timing."""
import numpy as np


def plot(cfg, profiles, segments, cycles, phase_events, phase_distance, phases,
         event_aligned, summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = dict(cue='#666666', lick='#2077b4', reward='#d4574c',
                  left_lick='#2077b4', right_lick='#dc8b23', lick_bout='#2077b4')
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True, sharex=True)
    for name, group in segments.groupby('segment_start_min'):
        axes[0].plot(group.lag_s, group.mean_distance, color='#acbbc7', alpha=.65, lw=.8)
    axes[0].plot(profiles.lag_s, profiles.mean_distance, color='#164f75', lw=2.3,
                 label='All 10 minutes; thin lines = 2-minute sections')
    axes[0].set(ylabel='Mean cosine distance\nLower = more similar', title='Latent recurrence versus elapsed time')
    axes[0].legend(frameon=False, fontsize=9)
    for name, label in [('cue', 'Cue'), ('lick', 'All licks'), ('reward', 'Water delivery')]:
        axes[1].plot(profiles.lag_s, profiles[f'{name}_autocorrelation'], color=colors[name], lw=1.8, label=label)
    axes[1].axhline(0, color='#888888', lw=.7)
    axes[1].set(ylabel='Event-count autocorrelation', title='Repeated events · counts in preceding 1 s, matching latent context')
    axes[1].legend(frameon=False, ncol=3)
    bins = np.arange(0, max(cfg.maximum_lag_s, cycles.interval_s.max()) + .5, .5)
    axes[2].hist(cycles.interval_s, bins=bins, color='#8aa5ba', edgecolor='white')
    axes[2].axvline(cycles.interval_s.median(), color='#334c5c', ls='--', label=f'Median {cycles.interval_s.median():.2f} s')
    count = int((cycles.interval_s > cfg.maximum_lag_s).sum())
    axes[2].set(ylabel='Consecutive cue pairs', xlabel='Time lag / cue-to-cue interval (s)',
                title=f'{len(cycles)} complete cue cycles; {count} interval(s) above {cfg.maximum_lag_s:g} s outside this view')
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.axvspan(5, 7, color='#e2b35b', alpha=.15)
        ax.set_xlim(0, cfg.maximum_lag_s)
        ax.set_xticks(np.arange(0, cfg.maximum_lag_s + 1, 2))
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · recording minutes 50–60\n'
                 'Does the sub-10-second recurrence match task timing? Shading: 5–7 s', fontsize=15)
    fig.savefig(output / 'recurrence_and_event_timing.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    ax = axes[0, 0]
    im = ax.imshow(phase_distance, origin='lower', extent=[0, 1, 0, 1], aspect='equal', cmap='viridis')
    ax.plot([0, 1], [0, 1], color='white', lw=.8, alpha=.7, ls='--')
    ax.set(xlabel='Phase in next trial', ylabel='Phase in current trial',
           title='Adjacent trials · mean latent distance\nDarker diagonal = return to a similar trial phase')
    fig.colorbar(im, ax=ax, shrink=.7, label='Cosine distance')
    ax = axes[0, 1]
    ax.bar([0, 1], [summary['phase_blocked_r2'], summary['phase_shift_median_r2']], color=['#24759b', '#a8aeb4'])
    ax.plot([0, 0], [summary['phase_blocked_r2_ci_low'], summary['phase_blocked_r2_ci_high']], color='#263238', lw=2)
    ax.axhline(0, color='#777777', lw=.7)
    ax.set(xticks=[0, 1], xticklabels=['Actual cue phase', 'Random phase shifts'],
           ylabel='Held-out temporal-block R²', title='Shared phase predicts within-trial latent variation\n2-min holdouts; adjacent trials excluded; trial-centered')
    ax.text(.05, .96, f"R² = {summary['phase_blocked_r2']:.3f}\n"
            f"Exploratory shift tail = {summary['phase_shift_upper_tail']:.3f}",
            transform=ax.transAxes, va='top', fontsize=10)
    ax = axes[1, 0]
    for name, label in [('left_lick', 'Left licks'), ('right_lick', 'Right licks'), ('reward', 'Water deliveries')]:
        group = phase_events.loc[phase_events.event.eq(name)].groupby('phase').rate_hz.mean()
        ax.plot(group.index, group, color=colors[name], label=label, lw=2)
    ax.set(xlabel='Phase: current cue (0) → next cue (1)', ylabel='Mean event rate (Hz)',
           title='Where do licks and rewards occur in the cycle?', xlim=(0, 1))
    ax.legend(frameon=False)
    ax = axes[1, 1]
    for name, label in [('cue', 'Cue'), ('lick_bout', 'Lick-bout onset'), ('reward', 'Water delivery')]:
        group = event_aligned.loc[event_aligned.event.eq(name)]
        ax.plot(group.offset_s, group.pc1, color=colors[name], label=f'{label} (n={int(group.event_count.iloc[0])})', lw=1.8)
    ax.axvline(0, color='#777777', ls='--', lw=.8)
    ax.axhline(0, color='#777777', lw=.6)
    ax.set(xlabel='State-window end relative to event (s)', ylabel='Mean PC1 change from pre-event baseline',
           title=f"Event-aligned latent response · PC1: {summary['pc1_variance']:.1%} variance\n"
                 'Cue, licking, and reward effects overlap')
    ax.legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'December 10 · minutes 50–60 · {summary["cycles"]} complete cue cycles\n'
                 'Variable-duration trials aligned by relative phase; each state includes preceding 1 s', fontsize=14)
    fig.savefig(output / 'trial_phase_and_event_alignment.png', dpi=180, facecolor='white')
    plt.close(fig)
