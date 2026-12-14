"""Figures for conditional neuron response groups."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import Patch
from sklearn.decomposition import PCA

from src.experiments.reconstruction.pooled_data import CONDITIONS

GROUP_COLORS = ['#4477aa', '#66ccee', '#228833', '#ccbb44', '#ee6677', '#aa3377', '#999933', '#882255']
TASK_COLORS = ['#cc79a7', '#7b3294', '#e69f00', '#009e73']
REGION_COLORS = {'CP': '#c99712', 'ACB': '#344e66'}
CELL_COLORS = {'D1': '#7b3294', 'D2': '#008a45', 'Unlabeled': '#bdbdbd'}


def save(fig, output, name, cfg):
    fig.savefig(output / f'{name}.png', dpi=cfg.dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def make_figures(output, cfg, trials, units, states, train, contexts, info, labels, neuron_order,
                 curves, observed, templates, times, group_observed, group_prediction, bands, scores, memberships):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    groups, responses = cfg.trial_groups, cfg.response_groups
    colors = GROUP_COLORS[:groups]
    response_colors = GROUP_COLORS[:responses]
    names = [f'T{k + 1}' for k in range(groups)]
    response_names = [f'R{k + 1}' for k in range(responses)]
    task_names = ['Left reward', 'Right reward', 'Left omission', 'Right omission']
    x = np.arange(groups)

    fig = plt.figure(figsize=(13, 9), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[2, 1])
    ax = fig.add_subplot(grid[0, 0])
    pca = PCA(2).fit(states[train])
    coordinates = pca.transform(states)
    for k in range(groups):
        take = contexts == k
        ax.scatter(*coordinates[take & train].T, s=20, c=colors[k], alpha=.7, label=names[k])
        ax.scatter(*coordinates[take & ~train].T, s=40, c=colors[k], edgecolors='black', linewidths=.7)
    ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.0%})',
           ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.0%})',
           title='Groups fit in all 64 dimensions\nBlack outlines: held-out trials')
    ax.legend(ncol=3, frameon=False, loc='upper left')
    ax = fig.add_subplot(grid[0, 1])
    base = np.zeros(groups)
    for condition, color, name in zip(CONDITIONS, TASK_COLORS, task_names):
        ax.bar(x, info[condition], bottom=base, color=color, label=name)
        base += info[condition]
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1), ylabel='Fraction of training trials', title='Behavioral composition')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.1), ncol=2, frameon=False)
    ax = fig.add_subplot(grid[1, :])
    for k in range(groups):
        take = contexts == k
        ax.scatter(trials.loc[take, 'onset_s'] / 60, np.full(take.sum(), k), c=colors[k], s=15)
        val = take & ~train
        ax.scatter(trials.loc[val, 'onset_s'] / 60, np.full(val.sum(), k), c=colors[k], s=35,
                   edgecolors='black', linewidths=.6)
    ax.set(yticks=x, yticklabels=names, xlabel='Recording time (min)', ylabel='Trial group',
           title='Trial groups across the recording; labels ordered by training median time')
    fig.suptitle('December 10 · Trial-latent contexts', fontsize=19)
    save(fig, output, 'trial_contexts', cfg)

    fig = plt.figure(figsize=(12, 12))
    grid = fig.add_gridspec(2, 3, width_ratios=[.13, .13, 7], height_ratios=[1, 6],
                           left=.13, right=.96, top=.89, bottom=.21, hspace=.12, wspace=.025)
    top = fig.add_subplot(grid[0, 2])
    base = np.zeros(groups)
    for condition, color in zip(CONDITIONS, TASK_COLORS):
        top.bar(x, info[condition], bottom=base, color=color, width=.96)
        base += info[condition]
    top.set(xlim=(-.5, groups - .5), ylim=(0, 1), xticks=[], yticks=[0, 1], ylabel='Task mix')
    for k in range(groups):
        top.text(k, 1.08, f'{info.train_trials.iloc[k]} train / {info.heldout_trials.iloc[k]} held out',
                 ha='center', fontsize=8)
    ax = fig.add_subplot(grid[1, 2])
    ax.imshow(labels[neuron_order], aspect='auto', interpolation='nearest',
              cmap=ListedColormap(response_colors), vmin=-.5, vmax=responses - .5)
    ax.set(xticks=x, xticklabels=names, yticks=[], xlabel='Trial-latent group (same response colors across columns)')
    for col, (field, palette, title) in enumerate([('ccf_acronym', REGION_COLORS, 'Region'), ('label', CELL_COLORS, 'Type')]):
        strip = fig.add_subplot(grid[1, col])
        strip.imshow(np.array([to_rgba(palette.get(v, '#bdbdbd')) for v in units.iloc[neuron_order][field]])[:, None],
                     aspect='auto', interpolation='nearest')
        strip.set(xticks=[], title=title)
        strip.title.set_fontsize(8)
        strip.title.set_rotation(90)
        if col == 0:
            strip.set(yticks=[0, 99, 199, 299, len(units) - 1], yticklabels=[1, 100, 200, 300, len(units)],
                      ylabel='Neuron rank · similar membership patterns together')
        else:
            strip.set_yticks([])
        for spine in strip.spines.values():
            spine.set_visible(False)
    fig.suptitle('December 10 · Neuron response groups across trial contexts', y=.98, fontsize=18)
    fig.text(.5, .945, 'One row = the same neuron in every column; colors identify shared decoded response templates', ha='center')
    fig.legend([Patch(color=c) for c in TASK_COLORS], task_names, ncol=4, loc='upper center', bbox_to_anchor=(.5, .93), frameon=False)
    fig.legend([Patch(color=c) for c in response_colors], response_names, ncol=responses,
               loc='lower center', bbox_to_anchor=(.5, .09), frameon=False, title='Response group')
    palette = {**REGION_COLORS, **CELL_COLORS}
    fig.legend([Patch(color=c) for c in palette.values()], list(palette), ncol=5,
               loc='lower center', bbox_to_anchor=(.5, .045), frameon=False)
    fig.text(.5, .022, 'Groups and templates fit training trials only. Column order is not a consecutive-trial transition sequence.', ha='center', fontsize=10)
    save(fig, output, 'response_memberships', cfg)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True, layout='constrained')
    for k, ax in enumerate(axes.flat):
        if k >= responses:
            ax.set_visible(False)
            continue
        ax.axhline(0, color='#bbbbbb', lw=.8)
        ax.axvline(0, color='#999999', lw=.8)
        ax.plot(times, templates[k], color=response_colors[k], lw=2.8, label='Training template')
        ax.plot(times, group_prediction[k], color=response_colors[k], lw=1.8, ls='--', label='Prediction, held-out mix')
        ax.plot(times, group_observed[k], color='#222222', lw=1.6, label='Observed, hidden bins')
        ax.fill_between(times, *bands[k], color='#555555', alpha=.16, linewidth=0)
        members = np.where(labels == k)[0]
        cp = np.mean(units.iloc[members].ccf_acronym.eq('CP'))
        d1 = np.mean(units.iloc[members].label.eq('D1'))
        d2 = np.mean(units.iloc[members].label.eq('D2'))
        ax.set_title(f'R{k + 1} · {len(members)} neuron–context pairs\nCP {cp:.0%} · D1 {d1:.0%} · D2 {d2:.0%}', color=response_colors[k])
    axes.flat[0].legend(frameon=False, fontsize=9)
    fig.supxlabel('Time from lick-bout onset (s)')
    fig.supylabel('Baseline-relative firing change / fixed neuron scale')
    fig.suptitle('Shared response templates and held-out activity\nShading: 95% time-block bootstrap interval; one neuron may belong to different groups across contexts', fontsize=15)
    save(fig, output, 'response_templates', cfg)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout='constrained')
    base = np.zeros(groups)
    for k in range(responses):
        values = (labels == k).mean(0)
        axes[0].bar(x, values, bottom=base, color=response_colors[k], label=f'R{k + 1}')
        base += values
    axes[0].set(xticks=x, xticklabels=names, ylim=(0, 1), ylabel='Fraction of neurons', title='Response-group membership')
    axes[0].legend(ncol=3, frameon=False, fontsize=9)
    for ax, field, palette, title in zip(axes[1:], ['ccf_acronym', 'label'], [REGION_COLORS, CELL_COLORS], ['Anatomy', 'Recorded cell type']):
        base = np.zeros(responses)
        for name, color in palette.items():
            values = np.array([np.mean(units.iloc[np.where(labels == k)[0]][field].eq(name)) for k in range(responses)])
            ax.bar(np.arange(responses), values, bottom=base, color=color, label=name)
            base += values
        ax.set(xticks=np.arange(responses), xticklabels=response_names, ylim=(0, 1), title=title)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle('December 10 · Composition of conditional response groups', fontsize=17)
    fig.supxlabel('Anatomy/type counts use neuron–context memberships; neurons can contribute more than once.')
    save(fig, output, 'group_composition', cfg)

    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
    rows = scores.iloc[1:]
    ax.barh(rows.predictor, rows.improvement_percent,
            color=['#999999', '#66ccee', '#bbbbbb', '#9999bb', '#4477aa', '#228833'])
    ax.errorbar(rows.improvement_percent, np.arange(len(rows)),
                xerr=np.stack([np.maximum(0, rows.improvement_percent - rows.gain_low),
                                np.maximum(0, rows.gain_high - rows.improvement_percent)]), fmt='none', color='#222222', capsize=4)
    ax.axvline(0, color='#222222', lw=1)
    ax.invert_yaxis()
    ax.set(xlabel='Hidden-bin MSE reduction versus each neuron’s training mean (%)',
           title='Held-out prediction: does trial context help?\n95% paired time-block bootstrap intervals; positive = lower error')
    save(fig, output, 'heldout_validation', cfg)

    # Examples fixed by the user's previous units, without selecting for validation agreement.
    example_ids = [159, 136, 132, 386]
    fig = plt.figure(figsize=(16, 10), layout='constrained')
    subfigures = fig.subfigures(2, 2)
    for subfig, unit in zip(subfigures.flat, example_ids):
        matching = np.flatnonzero(units.id.to_numpy() == unit)
        if not len(matching):
            continue
        u = matching[0]
        axes = subfig.subplots(1, 2, sharex=True, sharey=True)
        for g in range(groups):
            axes[0].plot(times, curves[g, u], c=colors[g], lw=1.6)
            axes[1].plot(times, observed[g, u], c=colors[g], lw=1.3)
        for ax, title in zip(axes, ['Decoded context means (training)', 'Observed means (held-out hidden bins)']):
            ax.axvline(0, color='#aaaaaa', lw=.7)
            ax.axhline(0, color='#aaaaaa', lw=.7)
            ax.set_title(title, fontsize=10)
        subfig.suptitle(f'Unit {unit} · {units.iloc[u].ccf_acronym} · {units.iloc[u].label}')
        subfig.supxlabel('Time from bout onset (s)', fontsize=10)
        subfig.supylabel('Scaled firing change', fontsize=10)
    fig.suptitle('December 10 · Familiar neurons across latent trial contexts', fontsize=19)
    fig.legend([Patch(color=c) for c in colors], names, loc='outside lower center', ncol=groups, frameon=False)
    save(fig, output, 'example_neurons', cfg)

    sections = [('trial_contexts', 'Trial contexts'), ('response_memberships', 'Conditional neuron groups'),
                ('response_templates', 'Shared templates and observed responses'), ('group_composition', 'Group composition'),
                ('heldout_validation', 'Held-out prediction'), ('example_neurons', 'Individual neurons')]
    changed = int((memberships.distinct_response_groups > 1).sum())
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Conditional neuron response groups</title>
<style>body{font:16px system-ui;max-width:1500px;margin:32px auto;padding:0 24px;color:#172033}img{width:100%}p{line-height:1.6}a{margin-right:16px}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}</style>
<h1>December 10 · Neuron response groups across trial contexts</h1>
''' + f'<p>Epoch 100; {len(units)} neurons; {train.sum()} training trials and {(~train).sum()} held-out trials. '
    f'{groups} trial groups fit by K-means in the original 64D trial latent space. Held-out trials assigned to nearest training centroid. '
    f'{responses} response templates fit jointly across all training neuron–context mean decoder curves, with equal weight per neuron–context. '
    'No per-curve normalization: sustained increases, suppression, timing, and amplitude all contribute. '
    'Responses retain the model’s training-derived per-neuron scale and baseline subtraction.</p>'
    f'<p>{changed}/{len(units)} neurons occupy more than one response group across contexts. '
    'This describes the model; it does not by itself establish switching in observed activity. Columns are trial groups, not sequential time steps. '
    'Group counts are exploratory display resolutions, not an estimate of the number of biological cell types. '
    'Initialization stability is saved in <a href="initialization_stability.csv">this table</a>.</p>'
    '<p>Observed validation curves and all error scores use only hidden 100 ms bins. '
    'The trial encoder still sees visible population activity, the measured trial baseline, and bout events. '
    'Context predictions average training decoder outputs; the full decoder uses each held-out trial’s masked input. '
    'Baselines use training-only neuron means or choice/outcome means. Error scores give each held-out trial equal weight. '
    'Intervals resample the ten held-out time blocks; the same held-out set selected the model checkpoint. '
    'Task, time, and bout duration may jointly organize the latent groups.</p>'
    + scores.to_html(index=False, float_format=lambda v: f'{v:.3f}')
    + '<p><a href="neuron_memberships.csv">Neuron memberships</a><a href="context_summary.csv">Trial-group composition</a>'
    '<a href="conditional_response_curves.csv">Predicted and observed curves</a></p>'
    + ''.join(f'<h2>{title}</h2><a href="{name}.png"><img src="{name}.png" alt="{title}"></a>' for name, title in sections))
