"""Observed-template fidelity, coverage, and clustering stability figures."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator

from src.experiments.reconstruction.condition_neuron_states import CONDITIONS
from src.experiments.reconstruction.neuron_state_gallery import COLORS


METHOD_COLORS = dict(ward='#0072b2', average='#d55e00', spectral='#009e73')
METHOD_NAMES = dict(ward='Ward', average='Average linkage', spectral='Spectral')


def spectral_preview(cfg):
    """Change assignments while preserving the reference figure's groups and UMAPs."""
    from pathlib import Path
    import pandas as pd
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.condition_neuron_states import plot_preview
    from src.experiments.reconstruction.condition_state_comparison import excluded_templates

    source, comparison = Path(cfg.source), Path(cfg.output)
    reference = source/'neuron_state_gallery/condition_three_trials_umap'
    output = comparison/'spectral_preview'
    output.mkdir(parents=True, exist_ok=True)
    original_cfg = OmegaConf.load(reference/'config.yaml')
    if original_cfg.unit_id != cfg.unit_id or original_cfg.trials_per_group != cfg.trials_per_group:
        raise ValueError('Reference figure and comparison must use identical unit and averaging settings')
    original_counts = pd.read_csv(reference/'summary.csv').set_index('condition')['states']
    coordinates = pd.read_csv(reference/'umap_coordinates.csv')
    old_trials = pd.read_csv(reference/'trial_assignments.csv')
    trial_groups = pd.read_csv(comparison/'trial_groups.csv')
    for column in ['trial', 'condition', 'group']:
        np.testing.assert_array_equal(old_trials.sort_values('trial')[column],
                                      trial_groups.sort_values('trial')[column])
    units = pd.read_csv(source/'recordings/2024-12-10/units.csv')
    unit = units[units.id.eq(cfg.unit_id)].iloc[0]
    results, group_labels = [], []
    with np.load(comparison/'cache/response_comparison.npz') as cache:
        for condition in CONDITIONS:
            k = int(original_counts[condition])
            labels = cache[f'{condition}_spectral_k{k}_labels']
            observed = cache[f'{condition}_observed']
            weights = cache[f'{condition}_weights']
            points = coordinates[coordinates.condition.eq(condition)].sort_values('group')
            np.testing.assert_array_equal(points.group, np.arange(1, len(labels)+1))
            np.testing.assert_array_equal(points.trials, weights)
            _, templates, _ = excluded_templates(observed, weights, labels)
            sizes = [int(weights[labels==state].sum()) for state in np.unique(labels)]
            results.append(dict(condition=condition, counts=observed,
                similarity=cache[f'{condition}_cosine_similarity'], labels=labels, k=k,
                curves=list(templates.values()), state_sizes=sizes,
                umap=points[['umap_1', 'umap_2']].to_numpy()))
            group_labels.extend(dict(condition=condition, group=i+1, state=int(label))
                                for i, label in enumerate(labels))
            print(condition, 'spectral states', k, 'trial counts', sizes, flush=True)
    group_labels = pd.DataFrame(group_labels)
    new_trials = trial_groups.merge(group_labels, on=['condition', 'group'], validate='many_to_one')
    if len(new_trials) != len(old_trials) or new_trials.trial.nunique() != len(old_trials):
        raise ValueError('Spectral preview lost or duplicated trials')
    new_trials.to_csv(output/'trial_assignments.csv', index=False)
    coordinates.drop(columns='state').merge(group_labels, on=['condition', 'group'],
                                            validate='one_to_one').to_csv(output/'umap_coordinates.csv', index=False)
    original_cfg.output = str(output)
    original_cfg.clustering_label = 'Spectral clustering'
    original_cfg.state_counts = {c: int(original_counts[c]) for c in CONDITIONS}
    original_cfg.method = ('Spectral assignments from the saved three-trial method comparison. State counts '
        'fixed to the original displayed figure, not reselected: left reward 2, right reward 2, left omission 2, '
        'right omission 3. Same observed group means, original cosine matrices and saved UMAP coordinates. '
        'Spectral affinity exp(-cosine_distance/median_offdiagonal_distance), zero diagonal, cluster_qr assignment. '
        'Curves are descriptive observed state means with equal original-trial weights; labels local per condition.')
    OmegaConf.save(original_cfg, output/'config.yaml')
    plot_preview(output, unit, results, original_cfg)
    print(output.resolve(), flush=True)


def plot_comparison(output, summary, panels, cfg):
    fig, axes = plt.subplots(4, 4, figsize=(17, 13), layout='constrained', sharex=True)
    for column, condition in enumerate(CONDITIONS):
        subset = summary[summary.condition.eq(condition)]
        baseline = subset[subset.method.eq(cfg.methods[0])].sort_values('k')
        for method in cfg.methods:
            data = subset[subset.method.eq(method)].sort_values('k')
            color = METHOD_COLORS[method]
            for row, metric in enumerate(['r', 'r2']):
                axes[row, column].plot(data.k, data[f'common_median_{metric}'], '.-', color=color,
                                       label=METHOD_NAMES[method], lw=1.5)
            axes[2, column].plot(data.k, data.coverage_r2*100, '.-', color=color)
            axes[3, column].plot(data.k, data.ari_mean, '.-', color=color)
            axes[3, column].fill_between(data.k, data.ari_p10, data.ari_p90, color=color, alpha=.10)
        for row, metric in enumerate(['r', 'r2']):
            axes[row, column].plot(baseline.k, baseline[f'baseline_common_median_{metric}'], '--',
                color='#777777', label='Condition mean', lw=1.3)
            axes[row, column].axhline(0, color='#bbbbbb', lw=.7)
        axes[0, column].set_title(condition.replace('_', ' · ').title())
        axes[2, column].plot(baseline.k, 100*baseline.common_groups_r2/baseline.groups, ':',
                            color='black', label='Common scoring coverage')
        axes[2, column].set_ylim(-3, 103)
        axes[3, column].set_ylim(-.05, 1.05)
        axes[3, column].set_xlabel('Number of states')
        for ax in axes[:, column]:
            ax.set_xticks([2, 4, 6, 8, 10])
            ax.grid(alpha=.15)
            ax.spines[['top', 'right']].set_visible(False)
    for row, label in enumerate(['Median Pearson r', 'Median direct R²', 'Scorable groups (%)', 'Resampling stability · ARI']):
        axes[row, 0].set_ylabel(label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], color='black', linestyle=':'))
    labels.append('Common scoring coverage')
    fig.legend(handles, labels, loc='outside lower center', ncol=5, frameon=False,
               title='Stability shading: 10–90% of resampling results')
    fig.suptitle(f'Unit {cfg.unit_id} · Three-trial response-template comparison\n'
                 'r and R² use the same scorable groups across methods at each state count', fontsize=17)
    fig.savefig(output/'method_comparison.png', dpi=cfg.dpi)
    plt.close(fig)

    k = cfg.example_k
    maximum = max(panel['observed'].max() for panel in panels.values())
    norm = Normalize(0, np.log1p(maximum))
    cmap = plt.get_cmap('Reds').copy()
    cmap.set_bad('#bdbdbd')
    fig = plt.figure(figsize=(17, 15), layout='constrained')
    grid = fig.add_gridspec(5, 4, height_ratios=[1, 1, 1, 1, .07])
    for row, condition in enumerate(CONDITIONS):
        panel = panels[condition]
        n = len(panel['observed'])
        for column, method in enumerate(['observed']+list(cfg.methods)):
            ax = fig.add_subplot(grid[row, column])
            if method == 'observed':
                values, title = panel['observed'], 'Observed'
            else:
                result = panel['results'][method, k]
                values = result['prediction']
                stat = summary[summary.condition.eq(condition)&summary.method.eq(method)&summary.k.eq(k)].iloc[0]
                title = f'{METHOD_NAMES[method]} · r {stat.common_median_r:.2f} · R² {stat.common_median_r2:.2f}'
                strip = ax.inset_axes([-.035, 0, .017, 1])
                strip.imshow(result['labels'][:, None]-1, aspect='auto', interpolation='nearest',
                             cmap=ListedColormap(COLORS), vmin=0, vmax=9)
                strip.set_axis_off()
                ax.tick_params(axis='y', pad=12)
            ax.imshow(np.log1p(values), cmap=cmap, norm=norm, aspect='auto', interpolation='nearest',
                      extent=(-.5, 3, n+.5, .5))
            ax.axvline(0, color='#009e73', lw=.8)
            ax.set_title(title, fontsize=11)
            ax.set_xticks([-.5, 0, 1, 2, 3])
            ax.set_yticks(np.unique(np.linspace(1, n, 4).round().astype(int)))
            if column == 0:
                ax.set_ylabel(condition.replace('_', ' · ').title()+'\nTrial group · chronological')
            if row == 3:
                ax.set_xlabel('Time from bout onset (s)')
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_subplot(grid[4, :]), orientation='horizontal')
    ticks = MaxNLocator(nbins=6).tick_values(0, maximum)
    ticks = ticks[(ticks>=0)&(ticks<=maximum)]
    bar.set_ticks(np.log1p(ticks), labels=[f'{v:g}' for v in ticks])
    bar.set_label('Average spikes / 100-ms bin (log colors) · gray: no other group in the state')
    fig.suptitle(f'Unit {cfg.unit_id} · Observed responses versus assigned templates · {k} states\n'
                 'Each template excludes all trials in the evaluated three-trial group', fontsize=17)
    fig.savefig(output/f'observed_vs_templates_k{k}.png', dpi=cfg.dpi)
    plt.close(fig)

    fig, axes = plt.subplots(len(cfg.methods), 4, figsize=(17, 10), layout='constrained', sharex=True, sharey=True)
    curve_maximum = max(curve.max() for panel in panels.values() for method in cfg.methods
                        for curve in panel['results'][method, k]['templates'].values())
    for row, method in enumerate(cfg.methods):
        for column, condition in enumerate(CONDITIONS):
            ax = axes[row, column]
            panel = panels[condition]
            result = panel['results'][method, k]
            for label, curve in result['templates'].items():
                chosen = result['labels']==label
                ax.plot(-.45+.1*np.arange(35), curve, color=COLORS[label-1],
                        label=f'S{label}: {chosen.sum()} groups / {panel["weights"][chosen].sum()} trials')
            ax.axvline(0, color='#009e73', lw=.8)
            ax.set_xlim(-.5, 3)
            ax.set_ylim(0, curve_maximum*1.08)
            ax.legend(fontsize=7, frameon=False)
            if row==0:
                ax.set_title(condition.replace('_', ' · ').title())
            if column==0:
                ax.set_ylabel(METHOD_NAMES[method]+'\nMean spikes / 100-ms bin')
            if row==len(cfg.methods)-1:
                ax.set_xlabel('Time from bout onset (s)')
    fig.suptitle(f'Unit {cfg.unit_id} · State response templates · {k} states\n'
                 'Descriptive means include all members; evaluation uses leave-group-out templates', fontsize=16)
    fig.savefig(output/f'response_templates_k{k}.png', dpi=cfg.dpi)
    plt.close(fig)
