"""One figure per animal, with timelines and licking aligned by session."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def style(cfg):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#c9cdd2',
                         'axes.labelcolor': cfg.colors.ink, 'text.color': cfg.colors.ink,
                         'xtick.color': cfg.colors.ink, 'ytick.color': cfg.colors.ink,
                         'xtick.major.size': 0, 'ytick.major.size': 0,
                         'axes.linewidth': .6, 'savefig.facecolor': 'white'})


def draw_timelines(fig, grid, summary, trials, cfg, max_minutes):
    ticks = np.arange(0, max_minutes+1, 15)
    for i, row in summary.iterrows():
        t = trials.loc[trials.recording.eq(row.recording)]
        x = t.elapsed_minutes.to_numpy()
        tracks = grid[i, 0].subgridspec(4, 1, height_ratios=[1, .85, .7, .85], hspace=.18)
        schedule = fig.add_subplot(tracks[0])
        choices, omitted, latency = [fig.add_subplot(tracks[j], sharex=schedule)
                                     for j in range(1, 4)]
        for ax in [schedule, choices, omitted, latency]:
            ax.set_xlim(0, max_minutes)
            ax.set_xticks(ticks)
            ax.grid(axis='x', color=cfg.colors.grid, lw=.6)
            ax.spines['bottom'].set_visible(False)
            ax.tick_params(labelsize=9, pad=3, labelbottom=False)
            ax.set_axisbelow(True)
        for field, side in [('reward_probabilityL', 'left'), ('reward_probabilityR', 'right')]:
            schedule.step(np.r_[0, x, row.elapsed_minutes],
                          np.r_[t[field].iloc[0], t[field], t[field].iloc[-1]],
                          where='post', color=cfg.colors[side], lw=1.2)
        schedule.set(ylim=(-.03, .85), yticks=[0, .7])
        choices.set(ylim=(-1.5, 1.45), yticks=[1, 0, -1], yticklabels=['L', 'R', '–'])
        for side, code, y in [('left', 0, 1), ('right', 1, 0)]:
            for condition in ['reward', 'omission']:
                keep = t.animal_response.eq(code) & t.condition.eq(condition)
                choices.scatter(x[keep], np.full(keep.sum(), y), s=6,
                                facecolors=cfg.colors[side] if condition == 'reward' else 'white',
                                edgecolors=cfg.colors[side], linewidths=.45, zorder=3)
        missed = t.condition.eq('no_response')
        choices.scatter(x[missed], np.full(missed.sum(), -1), marker='|',
                        color=cfg.colors.muted, s=15, linewidths=.8)
        omitted.plot(x, t.rolling_no_response_pct, color=cfg.colors.ink, lw=1.3)
        omitted.axhline(0, color=cfg.colors.grid, lw=.7, zorder=0)
        omitted.set(ylim=(-5, 110), yticks=[0, 100])
        latency.scatter(x, t.response_latency_s, s=3, color='#aeb4bc', alpha=.45, linewidths=0)
        latency.plot(x, t.rolling_latency_s, lw=1.2, color=cfg.colors.ink)
        latency.set(ylim=(-.03, 1.0), yticks=[0, .5])
        for ax, label in zip([schedule, choices, omitted, latency],
                             ['Reward\nprobability', 'Choice', 'Omitted\n(%)', 'Latency\n(s)']):
            ax.text(-.05, .5, label, transform=ax.transAxes,
                    fontsize=9, va='center', ha='right')
        if i == len(summary)-1:
            latency.tick_params(labelbottom=True)
            latency.spines['bottom'].set_visible(True)
            latency.set_xlabel('Minutes from behavior start', fontsize=10, labelpad=6)
        height = fig.get_figheight()
        heading = schedule.get_position().y1+.14/height
        fig.text(schedule.get_position().x0, heading, row.date,
                 ha='left', va='center', fontsize=10, weight='bold')
        fig.text(schedule.get_position().x0+1.3/fig.get_figwidth(), heading,
                 f'n = {row.trials}', ha='left', va='center',
                 fontsize=9, color=cfg.colors.muted)


def draw_lick_panels(fig, grid, summary, licks, cfg, ymax):
    conditions = [('reward', 'Reward'), ('omission', 'Reward omission'), ('no_response', 'No response')]
    for i, row in summary.iterrows():
        for j, (condition, title) in enumerate(conditions):
            ax = fig.add_subplot(grid[i, j])
            selected = licks.loc[licks.recording.eq(row.recording) & licks.condition.eq(condition)]
            n = int(selected.trials.iloc[0])
            ax.axvline(0, color='#aeb4bc', lw=.8, zorder=0)
            ax.axvspan(0, 1, color='#f1f3f5', zorder=0)
            for side in ['left', 'right']:
                part = selected.loc[selected.side.eq(side)]
                ax.plot(part.time_s, part.smoothed_licks_per_s, color=cfg.colors[side], lw=1.4)
            ax.text(.98, .89, f'n = {n}', transform=ax.transAxes, ha='right', va='top',
                     fontsize=9, color=cfg.colors.muted)
            ax.set(xlim=tuple(cfg.licks.window_s), ylim=(0, ymax), xticks=[-2, 0, 2, 4],
                   yticks=[0, ymax/2, ymax])
            ax.tick_params(labelsize=9, pad=3, labelleft=j == 0, labelbottom=i == len(summary)-1)
            ax.grid(axis='y', color=cfg.colors.grid, lw=.6)
            ax.set_axisbelow(True)
            if i != len(summary)-1:
                ax.spines['bottom'].set_visible(False)
            else:
                ax.set_xlabel('Time from go cue (s)', fontsize=10, labelpad=6)
            if i == 0:
                ax.set_title(title, fontsize=11, pad=11, weight='bold')
            if j == 0:
                ax.set_ylabel('Licks/s', fontsize=9, labelpad=6)


def draw_animals(summary, trials, licks, cfg, output):
    style(cfg)
    # Common limits preserve comparisons across animals as well as sessions.
    max_minutes = float(np.ceil(summary.elapsed_minutes.max()/5)*5)
    ymax = float(np.ceil(licks.smoothed_licks_per_s.max()/2)*2)
    handles = [Line2D([], [], color=cfg.colors[s], lw=1.6, label=s.capitalize())
               for s in ['left', 'right']]
    handles += [Line2D([], [], marker='o', ls='', color=cfg.colors.ink, ms=4,
                       markerfacecolor=face, label=label)
                for label, face in [('Reward', cfg.colors.ink), ('Reward omission', 'white')]]
    handles.append(Line2D([], [], marker='|', ls='', color=cfg.colors.muted,
                          ms=6, label='No response'))
    paths = []
    for animal, sessions in summary.groupby('animal', sort=False):
        sessions = sessions.sort_values('session').reset_index(drop=True)
        n = len(sessions)
        gap = float(cfg.figure.row_gap)
        row_height = float(cfg.figure.session_row_height)
        height = 1.35+n*row_height+(n-1)*gap+.60
        fig = plt.figure(figsize=(cfg.figure.width, height))
        top = 1-1.35/height
        bottom = .60/height
        timeline_grid = fig.add_gridspec(n, 1, left=.10, right=.595, bottom=bottom, top=top,
                                        hspace=gap/row_height)
        lick_grid = fig.add_gridspec(n, 3, left=.64, right=.985, bottom=bottom, top=top,
                                    hspace=gap/row_height, wspace=.16)
        draw_timelines(fig, timeline_grid, sessions, trials, cfg, max_minutes)
        draw_lick_panels(fig, lick_grid, sessions, licks, cfg, ymax)
        fig.text(.025, 1-.28/height, f'Mouse {animal}', fontsize=13, weight='bold', va='center')
        fig.text(.10, 1-.62/height, 'Reward schedule, choices and participation',
                 fontsize=12, weight='bold')
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.095, 1-.77/height),
                   ncol=5, frameon=False, fontsize=9, handlelength=1.3, columnspacing=1.5)
        fig.text(.64, 1-.62/height, 'Cue-aligned licking', fontsize=12, weight='bold')
        path = output/f'animal_{animal}_behavior.png'
        fig.savefig(path, dpi=cfg.figure.dpi)
        plt.close(fig)
        paths.append(path)
    return paths
