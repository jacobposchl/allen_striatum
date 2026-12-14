"""Show template recurrence and propagated membership stability."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import Patch

from src.experiments.reconstruction.conditional_group_plots import GROUP_COLORS, REGION_COLORS, CELL_COLORS, save


def plot_results(cfg, output, trials, units, membership, templates, times, original_labels,
                 samples, probabilities, retention, summary, context_repeats, confusion, members, unit_summary):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    groups, responses = original_labels.shape[1], len(templates)
    colors = GROUP_COLORS[:responses]
    response_names = [f'R{k + 1}' for k in range(responses)]
    context_names = [f'T{k + 1}' for k in range(groups)]
    order = np.argsort(membership.display_rank.to_numpy())
    low, middle, high = np.nanquantile(samples, [.025, .5, .975], axis=0)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, sharey=True, layout='constrained')
    for k, ax in enumerate(axes.flat):
        ax.axhline(0, c='#bbbbbb', lw=.8)
        ax.axvline(0, c='#bbbbbb', lw=.8)
        for curve in samples[np.linspace(0, len(samples) - 1, 30).astype(int), k]:
            ax.plot(times, curve, color=colors[k], alpha=.09, lw=.7)
        ax.fill_between(times, low[k], high[k], color=colors[k], alpha=.2, label='Central 95% of refits')
        ax.plot(times, middle[k], color=colors[k], lw=2.4, label='Bootstrap median')
        ax.plot(times, templates[k], color='#222222', lw=1.8, ls='--', label='Original template')
        row = summary.iloc[k]
        ax.set_title(f'R{k + 1} · present {1 - row.missing_nearest_fraction:.0%} · near reference {row.near_reference_fraction:.0%}\n'
                     f'Original memberships retained: {row.mean_membership_retention:.0%}', color=colors[k], fontsize=12)
    axes.flat[0].legend(frameon=False, fontsize=9)
    fig.supxlabel('Time from lick-bout onset (s)')
    fig.supylabel('Baseline-relative firing change / fixed neuron scale')
    fig.suptitle(f'December 10 · Response templates across {cfg.repeats} time-block resamples\n'
                 'Both stages refitted; model fixed. Bands show refits where the family is present; missing families are counted separately.', fontsize=15)
    save(fig, output, 'template_stability', cfg)

    fig = plt.figure(figsize=(15, 11))
    grid = fig.add_gridspec(1, 5, width_ratios=[.13, .13, 5.5, .5, 5.5],
                           left=.075, right=.97, bottom=.21, top=.86, wspace=.035)
    for col, field, palette, title in [(0, 'ccf_acronym', REGION_COLORS, 'Region'), (1, 'label', CELL_COLORS, 'Type')]:
        ax = fig.add_subplot(grid[0, col])
        rgba = np.array([to_rgba(palette.get(v, '#bdbdbd')) for v in units.iloc[order][field]])[:, None]
        ax.imshow(rgba, aspect='auto', interpolation='nearest')
        ax.set(xticks=[], yticks=[])
        ax.set_title(title, rotation=90, fontsize=9)
        if col == 0:
            ax.set(yticks=[0, 99, 199, 299, len(units) - 1], yticklabels=[1, 100, 200, 300, len(units)],
                   ylabel='Neuron rank · original figure order')
        for spine in ax.spines.values():
            spine.set_visible(False)
    left = fig.add_subplot(grid[0, 2])
    left.imshow(original_labels[order], cmap=ListedColormap(colors), vmin=-.5, vmax=responses - .5,
                aspect='auto', interpolation='nearest')
    left.set(xticks=np.arange(groups), xticklabels=context_names, yticks=[], title='Original response memberships', xlabel='Reference trial context')
    right = fig.add_subplot(grid[0, 4])
    im = right.imshow(retention[order], cmap='viridis', vmin=0, vmax=1, aspect='auto', interpolation='nearest')
    right.set(xticks=np.arange(groups), xticklabels=context_names, yticks=[],
              title='How often the original response family returns', xlabel='Reference trial context')
    cax = fig.add_axes([.57, .13, .37, .017])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_label('Retention across refits and training trials in each reference context')
    cb.set_ticks([0, .2, .4, .6, .8, 1])
    cb.set_ticklabels(['0%', '20%', '40%', '60%', '80%', '100%'])
    fig.legend([Patch(color=c) for c in colors], response_names, ncol=3, frameon=False,
               loc='lower center', bbox_to_anchor=(.30, .105))
    palette = {**REGION_COLORS, **CELL_COLORS}
    fig.legend([Patch(color=c) for c in palette.values()], list(palette), ncol=5, frameon=False,
               loc='lower center', bbox_to_anchor=(.5, .035))
    fig.suptitle('December 10 · Which neuron memberships survive resampling?', fontsize=19, y=.98)
    fig.text(.5, .925, 'Same neurons and trial contexts in both panels. New trial-group assignments are propagated into response memberships.', ha='center')
    save(fig, output, 'membership_stability', cfg)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    rconf = np.stack([probabilities[original_labels == k].mean(0) for k in range(responses)])
    im = axes[0].imshow(rconf, cmap='Blues', vmin=0, vmax=1)
    axes[0].set(xticks=np.arange(responses), xticklabels=response_names, yticks=np.arange(responses),
                yticklabels=response_names, xlabel='Response label after resampling', ylabel='Original response group',
                title='Where original memberships go')
    for i in range(responses):
        for j in range(responses):
            axes[0].text(j, i, f'{rconf[i, j]:.0%}', ha='center', va='center', color='white' if rconf[i, j] > .55 else '#222222')
    fig.colorbar(im, ax=axes[0], shrink=.7, label='Mean membership fraction')
    values = [members.loc[members.original_response_group == k + 1, 'retention'].to_numpy() for k in range(responses)]
    violin = axes[1].violinplot(values, positions=np.arange(responses), showmedians=True, showextrema=False)
    for body, color in zip(violin['bodies'], colors):
        body.set_facecolor(color)
        body.set_alpha(.6)
    axes[1].axhline(cfg.membership_retention_threshold, c='#555555', ls='--', lw=1)
    axes[1].set(xticks=np.arange(responses), xticklabels=response_names, ylim=(-.02, 1.04),
                ylabel='Original label retention', title='Variation across neuron–context memberships')
    fig.suptitle('December 10 · Response-family membership stability (splits and mergers allowed)', fontsize=17)
    save(fig, output, 'response_membership_summary', cfg)

    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    x = np.arange(responses)
    ax.bar(x - .18, summary.one_to_one_membership_retention, width=.36, color='#888888', label='Forced one-to-one cluster correspondence')
    ax.bar(x + .18, summary.mean_membership_retention, width=.36, color=colors, label='Nearest response family; splits/mergers allowed')
    ax.set(xticks=x, xticklabels=response_names, ylim=(0, 1), ylabel='Mean original membership retention',
           title='Exact cluster correspondence versus response-family stability')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.08), frameon=False)
    save(fig, output, 'matching_comparison', cfg)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    im = axes[0].imshow(confusion, cmap='Blues', vmin=0, vmax=1)
    axes[0].set(xticks=np.arange(groups), xticklabels=context_names, yticks=np.arange(groups),
                yticklabels=context_names, xlabel='Matched trial group after resampling', ylabel='Original trial group',
                title='Trial-group assignments across refits')
    for i in range(groups):
        for j in range(groups):
            axes[0].text(j, i, f'{confusion[i, j]:.0%}', ha='center', va='center', color='white' if confusion[i, j] > .55 else '#222222')
    fig.colorbar(im, ax=axes[0], shrink=.7, label='Fraction of original training trials')
    values = [context_repeats.loc[context_repeats.context == k + 1, 'jaccard'].to_numpy() for k in range(groups)]
    axes[1].boxplot(values, positions=np.arange(groups), widths=.55, showfliers=False)
    axes[1].set(xticks=np.arange(groups), xticklabels=context_names, ylim=(0, 1),
                ylabel='Membership overlap (intersection / union)', title='How well each original trial group returns')
    fig.suptitle('December 10 · Trial-group stability under time-block resampling', fontsize=17)
    save(fig, output, 'trial_group_stability', cfg)

    ids = [159, 136, 132, 386]
    fig, ax = plt.subplots(figsize=(12, 5), layout='constrained')
    rows = np.array([np.flatnonzero(units.id.to_numpy() == unit)[0] for unit in ids])
    rgba = np.array([to_rgba(c) for c in colors])[original_labels[rows]]
    rgba[..., :3] = 1 - retention[rows, :, None] * (1 - rgba[..., :3])
    ax.imshow(rgba, aspect='auto', interpolation='nearest')
    for i, u in enumerate(rows):
        for k in range(groups):
            alternative = probabilities[u, k].argmax()
            text = f'R{original_labels[u, k] + 1}: {retention[u, k]:.0%}'
            if alternative != original_labels[u, k]:
                text += f'\nMost often R{alternative + 1}: {probabilities[u, k, alternative]:.0%}'
            ax.text(k, i, text, ha='center', va='center', fontsize=10,
                    color='white' if retention[u, k] > .7 and original_labels[u, k] in (0, 2, 5) else '#222222')
    ax.set(xticks=np.arange(groups), xticklabels=context_names, yticks=np.arange(len(ids)),
           yticklabels=[f'Unit {u}' for u in ids], xlabel='Reference trial context',
           title='Familiar neurons · original response group and retention\nPaler color = less stable original membership')
    save(fig, output, 'example_neuron_stability', cfg)

    stable = members.meets_retention_threshold.sum()
    all_stable = (unit_summary.stable_contexts == groups).sum()
    stable_differences = unit_summary.stable_context_dependent_grouping.sum()
    sections = [('template_stability', 'Template shapes across refits'), ('membership_stability', 'Every neuron’s memberships'),
                ('response_membership_summary', 'Membership retention and reassignment'),
                ('matching_comparison', 'Exact cluster correspondence versus response families'),
                ('trial_group_stability', 'Trial-group stability'), ('example_neuron_stability', 'Previously examined neurons')]
    method = f'''<p>{cfg.repeats} bootstrap repeats of the ten original recording-time segments (roughly 7.5 minutes each).
Each repeat samples ten blocks with replacement, using training trials only and retaining their multiplicity.
The 64D trial K-means is refit, neuron response curves are re-averaged within the new groups,
and the 35-bin response K-means is refit. Both stages retain six groups and use {cfg.kmeans_starts} initializations.
The epoch-100 network, trial embeddings, fixed masks, baseline estimates, and neuron scales stay fixed.
This measures clustering sensitivity within the fitted model; it does not include retraining uncertainty or establish the number of natural groups.</p>
<p>Each refitted response centroid is assigned to its nearest original template by Euclidean distance, retaining amplitude.
This allows a family to split into several clusters or be absent. When several candidates belong to a family, its nearest candidate is plotted.
“Present” means at least one candidate is nearest to that original template; “near-reference” additionally requires displacement less than
{cfg.template_displacement_threshold:.0%} of its distance to the nearest other original template. Missing families fail this criterion.
Shading is the central 95% of representative curves conditional on presence, not uncertainty in a single-trial spike response.
For comparison, the CSVs and a separate figure also retain forced one-to-one matching by minimum total squared distance.
This distinguishes reproducibility of exact six-cluster correspondences from preservation of broader response families.</p>
<p>For neuron memberships, every original anchor trial passes through its newly assigned trial group and that group’s neuron response label.
Frequencies are averaged across repeats and training trials within each fixed reference context, giving equal weight to each repeat.
Thus splits and mergers of trial groups propagate into membership stability; no forced trial-group matching is used for this calculation.
The separate trial-group figure uses one-to-one matching maximizing training-set Jaccard overlap.
Held-out trials never fit clusters or label correspondences; their propagated retention is also in the membership CSV.</p>
<p>The {cfg.membership_retention_threshold:.0%} retention cutoff is an explicit descriptive threshold, not a significance test or a probability that a biological class is true.
Primary membership stability uses nearest response-family correspondence, which can merge multiple fitted clusters; it does not establish six distinct clusters.
Resampling whole blocks changes the representation of task conditions and recording phases, including sometimes omitting a phase entirely.
The results therefore test dependence on particular portions of this recording.</p>'''
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Conditional response bootstrap validation</title>
<style>body{font:16px system-ui;max-width:1500px;margin:32px auto;padding:0 24px;color:#172033}img{width:100%}p{line-height:1.6}td,th{padding:7px;border:1px solid #ddd}table{border-collapse:collapse;font-size:14px}a{margin-right:16px}</style>
<h1>December 10 · Time-block validation of both clustering stages</h1>'''
    + f'<p><b>{stable}/{len(members)} neuron–context memberships</b> retain their original label at least {cfg.membership_retention_threshold:.0%} of the time. '
    f'{all_stable}/{len(units)} neurons meet this threshold in all six contexts. '
    f'{stable_differences}/{len(units)} neurons retain at least two different response labels in different contexts at this threshold.</p>'
    + method + summary.to_html(index=False, float_format=lambda x: f'{x:.3f}')
    + '<p><a href="neuron_membership_stability.csv">All neuron memberships and alternatives</a>'
      '<a href="template_stability.csv">Template stability summary</a><a href="neuron_stability.csv">Neuron summary</a>'
      '<a href="bootstrap_repeats.csv">Block draws and repeat metrics</a></p>'
    + ''.join(f'<h2>{title}</h2><a href="{name}.png"><img src="{name}.png" alt="{title}"></a>' for name, title in sections))
