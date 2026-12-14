"""Compact group physiology distributions and task-response comparisons."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter, ScalarFormatter
import numpy as np

from src.data.io import resolve


PALETTE = plt.get_cmap('tab10').colors


def distributions(axis, frame, feature, rng, horizontal=False):
    for position, (group, part) in enumerate(frame.groupby('group')):
        values = part[feature].to_numpy(float)
        valid = np.isfinite(values)
        values = values[valid]
        if not len(values):
            continue
        jitter = position+rng.uniform(-.26, .26, len(values))
        color = PALETTE[(group-1) % 10]
        q25, median, q75 = np.quantile(values, [.25, .5, .75])
        sua = part.loc[part.decoder_label.eq('sua'), feature].dropna()
        if horizontal:
            axis.scatter(values, jitter, color=color, s=8, alpha=.3, linewidths=0)
            axis.plot([q25, q75], [position]*2, color=color, lw=3)
            axis.scatter(median, position, color='white', edgecolors=color, s=27, zorder=4)
            if len(sua):
                axis.scatter(sua.median(), position, color='#222222', marker='x', s=20, linewidths=1, zorder=5)
        else:
            axis.scatter(jitter, values, color=color, s=7, alpha=.3, linewidths=0)
            axis.plot([position]*2, [q25, q75], color=color, lw=3)
            axis.scatter(position, median, color='white', edgecolors=color, s=27, zorder=4)
            if len(sua):
                axis.scatter(position, sua.median(), color='#222222', marker='x', s=20, linewidths=1, zorder=5)
    axis.set_axisbelow(True)
    axis.grid(axis='x' if horizontal else 'y', alpha=.13, lw=.6)
    if not horizontal:
        axis.set_xticks(range(frame.group.nunique()), sorted(frame.group.unique()))
        axis.set_xlabel('Group')


def physiology(frame, output, cfg):
    rng = np.random.default_rng(cfg.seed)
    panels = [
        ('session_mean_hz', 'Behavior-period firing rate', 'Hz', True),
        ('precue_test_hz', 'Pre-cue firing · −0.5 to 0 s', 'Hz', True),
        ('isi_cv2', 'Spike irregularity', 'ISI CV2', False),
        ('conditional_count_fano', 'Trial-count variability · 0–5 s', 'Within-condition Fano factor', True),
        ('trough_to_peak_ms', 'Trough-to-peak time', 'ms', False),
        ('trough_half_width_ms', 'Trough half-width', 'ms', True),
        ('peak_trough_magnitude_ratio', 'Post-trough peak / trough', 'Amplitude magnitude ratio', True),
        ('amplitude_uv', 'Waveform amplitude', 'µV', True)]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), layout='constrained')
    for axis, (feature, title, ylabel, log) in zip(axes.flat, panels):
        distributions(axis, frame, feature, rng)
        axis.set(title=title, ylabel=ylabel)
        if log:
            positive = frame[feature].gt(0).all()
            axis.set_yscale('log' if positive else 'symlog', **({} if positive else {'linthresh': .1}))
            ticks = {
                'session_mean_hz': [1, 2, 3, 5, 10, 20, 30, 50, 100],
                'precue_test_hz': [.1, .3, 1, 3, 10, 30, 100],
                'conditional_count_fano': [.1, .3, 1, 3, 10, 30, 100],
                'trough_half_width_ms': [.03, .05, .1, .2, .3, .5, 1, 2],
                'peak_trough_magnitude_ratio': [.03, .1, .3, 1, 3, 10],
                'amplitude_uv': [30, 50, 100, 200, 400, 600],
            }[feature]
            low, high = axis.get_ylim()
            axis.set_yticks([value for value in ticks if low <= value <= high])
            axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
            axis.yaxis.set_minor_formatter(NullFormatter())
            axis.set_ylabel(ylabel+' · log scale')
        else:
            axis.set_ylim(bottom=0)
    handles = [Line2D([], [], marker='o', markerfacecolor='white', markeredgecolor='#777777',
        color='#777777', lw=2, label='All units: median + IQR'),
        Line2D([], [], marker='x', color='#222222', linestyle='', label='SUA median')]
    fig.suptitle(f'Epoch {cfg.epoch} · firing and waveform statistics', fontsize=14)
    axes[0, 0].legend(handles=handles, frameon=False, fontsize=7, loc='upper left')
    fig.savefig(output/'firing_waveform_statistics.png')
    plt.close(fig)


def task_profiles(frame, overview, output, cfg):
    groups = sorted(frame.group.unique())
    events = ['cue', 'response', 'licking', 'outcome']
    matrix = overview.set_index('group').loc[groups, [event+'_percent' for event in events]].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.9), gridspec_kw={'width_ratios': [1.4, 1, 1]}, layout='constrained')
    mesh = axes[0].imshow(matrix, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    for row, group in enumerate(groups):
        for column, event in enumerate(events):
            percentage = matrix[row, column]
            count = int(overview.set_index('group').loc[group, event+'_supported'])
            axes[0].text(column, row, f'{percentage:.0f}%\n{count}/{int(overview.set_index("group").loc[group, "units"])}',
                ha='center', va='center', fontsize=8, color='white' if percentage > 55 else '#333333')
    axes[0].set(xticks=range(4), xticklabels=['Cue', 'Response', 'Licking', 'Outcome'],
        yticks=range(len(groups)), yticklabels=groups, ylabel='Group', title='Supported unique event contributions')
    axes[0].tick_params(length=0)
    axes[0].set_xticks(np.arange(5)-.5, minor=True)
    axes[0].set_yticks(np.arange(len(groups)+1)-.5, minor=True)
    axes[0].grid(which='minor', color='white', lw=1)
    fig.colorbar(mesh, ax=axes[0], label='Units in group (%)', fraction=.045, pad=.025)
    rng = np.random.default_rng(cfg.seed)
    for axis, metric, title, xlabel in zip(axes[1:],
            ['reward_minus_omission_hz', 'ipsi_minus_contra_hz'],
            ['Raw outcome contrast', 'Raw pre-action choice contrast'],
            ['Reward − omission (Hz)', 'Ipsilateral − contralateral (Hz)']):
        distributions(axis, frame, metric, rng, horizontal=True)
        axis.set(yticks=range(len(groups)), yticklabels=groups, ylim=(len(groups)-.5, -.5),
            xlabel=xlabel, title=title)
        axis.set_xscale('symlog', linthresh=1)
        ticks = [-30, -10, -3, -1, 0, 1, 3, 10, 30]
        low, high = axis.get_xlim()
        axis.set_xticks([x for x in ticks if low <= x <= high])
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.axvline(0, color='#777777', lw=.7, ls=':')
    fig.suptitle(f'Epoch {cfg.epoch} · task associations', fontsize=14)
    fig.savefig(output/'task_tuning_profiles.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), layout='constrained')
    for axis, event in zip(axes, events):
        distributions(axis, frame, event+'_bits_per_spike', rng)
        axis.set(title=event.capitalize(), ylabel='Held-out gain (bits/spike)')
        axis.set_yscale('symlog', linthresh=.001)
        axis.axhline(0, color='#777777', lw=.7, ls=':')
    fig.savefig(output/'event_model_gain_distributions.png')
    plt.close(fig)


def response_curves(frame, curves, times, output, cfg):
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.3))
    conditions = [('Omission · left', '#7d7d7d', '-'), ('Omission · right', '#7d7d7d', '--'),
        ('Reward · left', '#b8732c', '-'), ('Reward · right', '#b8732c', '--')]
    for axis, (group, part) in zip(axes.flat, frame.groupby('group')):
        group_curves = curves[part.unit_index.to_numpy()]
        for condition, (label, color, line) in enumerate(conditions):
            axis.plot(times, group_curves[:, condition].mean(0), color=color, ls=line, lw=1.5, label=label)
        axis.axvline(0, color='#999999', lw=.8, ls=':')
        axis.set(title=f'Group {group} · n={len(part)}', xlim=(times[0], times[-1]),
            xticks=[0, 2, 4], ylabel='Hz', ylim=(0, None))
        axis.title.set_color(PALETTE[(group-1) % 10])
        axis.grid(axis='y', alpha=.13, lw=.6)
    for axis in axes[-1]:
        axis.set_xlabel('Time from go cue (s)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, bbox_to_anchor=(.5, .94), frameon=False, fontsize=9)
    fig.suptitle('Raw held-out responses · equal weight per unit', fontsize=14, y=.99)
    fig.subplots_adjust(left=.05, right=.99, bottom=.09, top=.81, wspace=.3, hspace=.35)
    fig.savefig(output/'group_raw_test_responses.png')
    plt.close(fig)


def plot_results(frame, curves, times, overview, cfg):
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'figure.dpi': 140, 'savefig.dpi': 180})
    output = resolve(cfg.output)
    physiology(frame, output, cfg)
    task_profiles(frame, overview, output, cfg)
    response_curves(frame, curves, times, output, cfg)
