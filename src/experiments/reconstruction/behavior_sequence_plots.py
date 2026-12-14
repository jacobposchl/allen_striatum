"""Behavior trees and neuron response-profile hierarchy figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.cluster.hierarchy import dendrogram
from scipy.ndimage import gaussian_filter1d

from src.experiments.reconstruction.behavior_sequence_data import NODES

COLORS = ['#2a6fba', '#d57929', '#29967a', '#9657a5']


def select_examples(units, stability, full):
    table = stability.copy()
    table['selection_score'] = table.deviation_split_cosine.clip(lower=0)*np.linalg.norm(full.reshape(len(full), -1), axis=1)
    return table.sort_values('selection_score', ascending=False).groupby('animal', sort=False).head(1).neuron_index.to_numpy()


def draw_tree(output, units, curves, examples, coverage):
    fig = plt.figure(figsize=(19, 11), facecolor='white')
    background = fig.add_axes([0, 0, 1, 1]); background.set_axis_off()
    positions = {}
    for depth, y in [(1, .73), (2, .45), (3, .17)]:
        nodes = [n for n in NODES if len(n) == depth]
        for j, node in enumerate(nodes):
            positions[node] = ((j+.5)/len(nodes)*.94+.03, y)
    for node, (x, y) in positions.items():
        if len(node) > 1:
            px, py = positions[node[:-1]]
            background.plot([px, x], [py-.06, y+.09], color='#ccd2d8', lw=1.8, transform=fig.transFigure)
    times = -.5+(np.arange(35)+.5)*.1
    limit = np.max(np.abs(curves[examples]))*1.05
    for node, (x, y) in positions.items():
        ax = fig.add_axes([x-.052, y-.055, .104, .13])
        for color, index in zip(COLORS, examples):
            ax.plot(times, curves[index, NODES.index(node)], color=color, lw=1.35)
        ax.axvline(0, color='.65', ls=':', lw=.7); ax.axhline(0, color='.75', lw=.6)
        ax.set_ylim(-limit, limit); ax.set_xticks([0, 3]); ax.tick_params(labelsize=7)
        supported = coverage.loc[coverage.node.eq(node) & coverage.used_in_context]
        ax.set_title(f'{" → ".join(node)}\n{supported.fitting_trials.sum():,} fitting trials · {len(supported)} sessions', fontsize=9)
        if x > .15: ax.set_yticklabels([])
        ax.spines[['top', 'right']].set_visible(False)
    labels = [f'{units.iloc[i].animal} / {units.iloc[i].session} / unit {units.iloc[i].unit_id}' for i in examples]
    handles = [plt.Line2D([0], [0], color=c, lw=2) for c in COLORS[:len(examples)]]
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .915), ncol=2, frameon=False, fontsize=10)
    fig.suptitle('Behavior sequence tree: the same neurons across observed choice histories', fontsize=20, y=.985)
    fig.text(.5, .945, 'Outcomes and timing averaged over observed fitting contexts; identical context distribution for every neuron', ha='center', fontsize=11)
    fig.text(.012, .5, 'Predicted normalized response change\n(relative to the mean across nodes at that depth)', rotation=90, va='center', fontsize=11)
    fig.text(.5, .035, 'Time from current-trial bout onset (s)  •  Examples selected by fitting-block stability and effect size, one per animal\nBranches describe behavioral contexts; they do not progressively remove neurons.', ha='center', fontsize=10)
    fig.savefig(output/'behavior_sequence_tree.png', dpi=180); plt.close(fig)


def draw_hierarchy(output, units, decoded, ward, order, normalized):
    fig = plt.figure(figsize=(20, 11))
    grid = fig.add_gridspec(1, 5, width_ratios=[.65, 4.4, .18, .18, 7],
                           left=.025, right=.955, bottom=.17, top=.82, wspace=.25)
    ax = fig.add_subplot(grid[0, 0])
    dendrogram(ward, orientation='left', no_labels=True, color_threshold=0, above_threshold_color='#555b64', ax=ax)
    ax.set_axis_off()
    ax = fig.add_subplot(grid[0, 1])
    image = ax.imshow(normalized[order] @ normalized[order].T, vmin=-1, vmax=1, cmap='RdBu_r', origin='lower', aspect='auto', rasterized=True)
    ax.set_title('Cosine similarity of joint-latent profiles', fontsize=11)
    ax.set_xlabel('Neurons in Ward order'); ax.set_ylabel('Neurons in Ward order')
    bar = fig.add_axes([.105, .07, .235, .018])
    fig.colorbar(image, cax=bar, orientation='horizontal', label='Cosine similarity')
    handles = []
    for column, field in [(2, 'animal'), (3, 'cell_type')]:
        ax = fig.add_subplot(grid[0, column])
        labels, levels = pd.factorize(units[field].astype(str), sort=True)
        palette = plt.get_cmap('tab10')(np.arange(len(levels)))
        ax.imshow(labels[order, None], cmap=ListedColormap(palette), vmin=-.5, vmax=len(levels)-.5, origin='lower', aspect='auto')
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(field.replace('_', '\n'), fontsize=9)
        handles.extend([plt.Line2D([0], [0], marker='s', color=palette[i], lw=0, label=str(label)) for i, label in enumerate(levels)])
    ax = fig.add_subplot(grid[0, 4])
    matrix = decoded[order, -8:].reshape(len(order), -1)
    matrix /= np.maximum(np.sqrt(np.mean(matrix**2, axis=1, keepdims=True)), 1e-8)
    image = ax.imshow(matrix, vmin=-2.5, vmax=2.5, cmap='RdBu_r', origin='lower', aspect='auto')
    for j in range(1, 8): ax.axvline(j*35-.5, color='white', lw=.8)
    ax.set_xticks(np.arange(8)*35+17, NODES[-8:]); ax.set_yticks([])
    ax.set_xlabel('Three-choice history (each panel: −0.5 to +3 s from bout onset)')
    ax.set_title('Decoded response changes in the same neuron order', fontsize=11)
    bar = fig.add_axes([.61, .07, .28, .018])
    fig.colorbar(image, cax=bar, orientation='horizontal', label='Response change / neuron profile RMS')
    fig.suptitle('Neurons grouped by behavioral response profiles', fontsize=21, y=.98)
    fig.text(.5, .935, 'Ward on normalized 14-node × 256D profiles; no fixed number of neuron types', ha='center', fontsize=12)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .915), ncol=7, frameon=False)
    fig.savefig(output/'neuron_sequence_hierarchy.png', dpi=180); plt.close(fig)


def draw_validation(output, stability, validation):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    bins = np.linspace(-1, 1, 35)
    axes[0].hist(stability.profile_split_cosine, bins=bins, alpha=.65, color=COLORS[0], label='Full profile')
    axes[0].hist(stability.deviation_split_cosine, bins=bins, histtype='step', lw=2, color=COLORS[1], label='Neuron deviation from shared')
    axes[0].set_title('Independent fitting-block halves'); axes[0].set_xlabel('Median profile cosine across 3 splits'); axes[0].set_ylabel('Neurons'); axes[0].legend(fontsize=8)
    axes[1].hist(validation.latent_cosine, bins=bins, alpha=.65, color=COLORS[2], label='Behavior → latent → response')
    axes[1].hist(validation.raw_cosine, bins=bins, histtype='step', lw=2, color=COLORS[3], label='Behavior → spikes directly')
    axes[1].set_title(f'Held-out sequence-averaged responses\n{len(validation)} supported neurons'); axes[1].set_xlabel('Cosine of sequence-response contrasts'); axes[1].legend(fontsize=8)
    joined = validation.merge(stability[['neuron_index', 'deviation_split_cosine']], on='neuron_index')
    axes[2].scatter(joined.deviation_split_cosine, joined.latent_cosine, s=9, alpha=.35, color=COLORS[2])
    axes[2].set_xlabel('Neuron-specific profile stability'); axes[2].set_ylabel('Held-out response cosine'); axes[2].set_title('Stable coefficients vs observed agreement')
    for ax in axes: ax.spines[['top', 'right']].set_visible(False); ax.axvline(0, color='.5', lw=.6)
    fig.suptitle('Validation of behavior-sequence response profiles', fontsize=17)
    fig.tight_layout(); fig.savefig(output/'sequence_profile_validation.png', dpi=180); plt.close(fig)


def draw_examples(output, units, examples, predicted, observed, direct, counts, cfg):
    fig, axes = plt.subplots(len(examples), 8, figsize=(20, 2.7*len(examples)), squeeze=False)
    times = -.5+(np.arange(35)+.5)*.1
    rows = []
    for row, index in enumerate(examples):
        good = counts[index] >= cfg.minimum_test_trials
        if not good.any(): continue
        curves = [gaussian_filter1d(a[index]-np.nanmean(a[index, good], axis=0), 1, axis=-1) for a in [predicted, observed, direct]]
        limit = max(np.nanmax(np.abs(np.stack(curves)))*1.05, .01)
        for j, node in enumerate(NODES[-8:]):
            ax = axes[row, j]
            if good[j]:
                for values, color, label in zip(curves, [COLORS[2], '#333333', COLORS[3]], ['Latent-derived', 'Observed test mean', 'Direct spike ridge']):
                    ax.plot(times, values[j], color=color, lw=1.4, label=label)
            else: ax.text(.5, .5, 'Too few test trials', transform=ax.transAxes, ha='center', fontsize=8)
            ax.set_title(f'{node} · n={counts[index, j]}', fontsize=10)
            ax.set_ylim(-limit, limit); ax.set_xlim(-.5, 3); ax.set_xticks([0, 1, 2, 3]); ax.axvline(0, color='.6', ls=':', lw=.6); ax.axhline(0, color='.7', lw=.6)
            ax.spines[['top', 'right']].set_visible(False)
            if j == 0:
                unit = units.iloc[index]
                ax.set_ylabel(f'{unit.session} / unit {unit.unit_id}\nNormalized response contrast', fontsize=9)
            else: ax.set_yticklabels([])
        rows.append(dict(neuron_index=index, **units.iloc[index].drop('neuron_index').to_dict()))
    handles, labels = next((ax.get_legend_handles_labels() for ax in axes.flat if ax.lines and len(ax.get_legend_handles_labels()[0]) == 3), ([], []))
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.5, .96))
    fig.suptitle('Held-out sequence averages for examples chosen using fitting data only', fontsize=18, y=.995)
    fig.supxlabel('Time from current-trial bout onset (s); subtract each neuron’s mean across supported sequences')
    fig.tight_layout(rect=[0, .025, 1, .92]); fig.savefig(output/'heldout_sequence_examples.png', dpi=180); plt.close(fig)
    pd.DataFrame(rows).to_csv(output/'example_neurons.csv', index=False)


def plot(output, units, trials, contexts, decoded, full, ward, order, normalized, stability,
         validation, predicted, observed, direct, counts, coverage, cfg):
    examples = select_examples(units, stability, full)
    draw_tree(output, units, decoded, examples, coverage)
    draw_hierarchy(output, units, decoded, ward, order, normalized)
    draw_validation(output, stability, validation)
    draw_examples(output, units, examples, predicted, observed, direct, counts, cfg)
