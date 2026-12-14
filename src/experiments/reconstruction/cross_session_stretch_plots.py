"""Show averaged response curves and explicit session/animal provenance."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.reconstruction.cross_session_stretch_averages import shape


def plot_observed_comparison(members, curves, times, cfg, output):
    reference = shape(np.stack([shape(item['observed']) for item in curves
                                if item['scope'] == 'Original group']).mean(0))
    selected = members[members.scope.eq('Other-session matches')].head(6)
    lookup = {(item['scope'], item['rank']): item for item in curves}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True, layout='constrained')
    for ax, item in zip(axes.flat, selected.itertuples()):
        observed = shape(lookup[(item.scope, item.rank)]['observed'])
        correlation = float(np.mean(observed*reference))
        ax.plot(times, reference, color='#6b6b6b', linewidth=2.3, linestyle='--', label='Original six-neuron group')
        ax.plot(times, observed, color='#237dad', linewidth=2.3, label='Other-session neuron')
        ax.axvline(0, color='.75', linewidth=.8)
        ax.set(title=f'{item.session} · animal {item.animal} · U{item.unit_id}\n'
               f'{item.cell_type} / {item.region} · {item.valid_trials} trials averaged · shape r = {correlation:.2f}',
               xlabel='Time from bout onset (s)', ylabel='Shape after trial averaging (z-score)')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False)
    fig.suptitle('What the cross-session observed-shape mismatch looks like\n'
                 'Blue: first average 16–20 observed trials in Hz, then normalize the final curve\n'
                 'Gray: equal-neuron average of the original group’s trial-averaged shapes (December 12, trials 33–52)', fontsize=14)
    fig.savefig(output/'cross_session_observed_comparison.png', dpi=165)
    plt.close(fig)


def plot_results(members, curves, times, sessions, cfg, output):
    plot_observed_comparison(members, curves, times, cfg, output)
    scopes = ['Original group', 'Unrestricted matches', 'Other-session matches']
    curves_by_key = {(item['scope'], item['rank']): item for item in curves}
    palette = dict(zip(sorted(sessions), plt.get_cmap('tab20').colors))
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout='constrained')
    provenance = pd.crosstab(members.scope, members.session).reindex(scopes, fill_value=0)
    left = np.zeros(len(scopes))
    for session in provenance:
        values = provenance[session].to_numpy()
        if not values.any():
            continue
        axes[0, 0].barh(scopes, values, left=left, color=palette[session], label=session)
        for row, count in enumerate(values):
            if count:
                axes[0, 0].text(left[row]+count/2, row, str(count), ha='center', va='center', fontsize=10)
        left += values
    axes[0, 0].set(title='Where do the neurons come from?', xlabel='Distinct neurons in this neighborhood')
    axes[0, 0].legend(title='Session', fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1))
    cell_counts = pd.crosstab(members.scope, members.cell_type).reindex(scopes, fill_value=0)
    left = np.zeros(len(scopes))
    for cell, color in [('D1', '#8E44AD'), ('D2', '#15976E'), ('Untagged', '#BFC4CA')]:
        values = cell_counts.get(cell, pd.Series(0, index=scopes)).to_numpy()
        axes[0, 1].barh(scopes, values, left=left, color=color, label=cell)
        left += values
    axes[0, 1].set(title='Cell types of selected neurons', xlabel='Distinct neurons')
    axes[0, 1].legend(frameon=False)
    for scope, color in zip(scopes, ['#82619c', '#dc8a32', '#247da3']):
        group = members[members.scope.eq(scope)]
        axes[1, 0].scatter(group.other_windows_median_response_r, group.mean_observed_vs_reference_r,
                           color=color, s=40, alpha=.8, label=scope)
        axes[1, 1].scatter(group.latent_similarity, group.ordered_minus_permuted_median_similarity,
                           color=color, s=40, alpha=.8, label=scope)
    axes[1, 0].plot([-1, 1], [-1, 1], '--', color='.6')
    axes[1, 0].set(xlabel='Same neuron, other windows: median shape r', ylabel='Selected window: averaged observed shape r',
                   title='Does matching the stretch improve average response agreement?')
    axes[1, 0].legend(fontsize=9)
    axes[1, 1].axhline(0, color='.6', linestyle='--')
    axes[1, 1].set(xlabel='Ordered latent-trajectory cosine', ylabel='Ordered score − median reordered score',
                   title='Does trial order contribute beyond mean state?')
    fig.suptitle('Cross-session search around the original six-neuron group\n'
                 'Reference: December 12, trials 33–52 · best 20-trial stretch per donor neuron · average activity before comparing shape', fontsize=16)
    fig.savefig(output/'group_provenance_and_controls.png', dpi=165); plt.close(fig)
    provenance.to_csv(output/'group_session_counts.csv')
    pd.crosstab(members.scope, members.animal).reindex(scopes, fill_value=0).to_csv(output/'group_animal_counts.csv')

    fig, axes = plt.subplots(cfg.plot_neighbors, 2, figsize=(15, 3.1*cfg.plot_neighbors), layout='constrained')
    trace_rows = []
    for col, scope in enumerate(['Original group', 'Other-session matches']):
        subset = members[members.scope.eq(scope)].head(cfg.plot_neighbors)
        for row, item in enumerate(subset.itertuples()):
            data = curves_by_key[(scope, item.rank)]
            ax = axes[row, col]
            ax.fill_between(times, data['lower'], data['upper'], color='#247da3', alpha=.18)
            ax.plot(times, data['observed'], color='#247da3', linewidth=2, label='Observed trial average')
            ax.plot(times, data['reconstructed'], color='#df8327', linewidth=2, label='Reconstruction average')
            ax.axvline(0, color='.6', linewidth=.8)
            ax.set(title=f'{item.session} · animal {item.animal} · U{item.unit_id} · {item.cell_type} / {item.region}\n'
                   f'Trials {item.first_trial}–{item.last_trial} · n={item.valid_trials} · average raw/reconstruction r={item.mean_observed_vs_own_reconstruction_r:.2f}',
                   xlabel='Time from bout onset (s)', ylabel='Firing rate (Hz)')
            if row == 0:
                ax.legend(fontsize=9)
            trace_rows.append(pd.DataFrame(dict(scope=scope, rank=item.rank, session=item.session, unit_id=item.unit_id, time_s=times,
                observed_mean_hz=data['observed'], reconstructed_mean_hz=data['reconstructed'],
                observed_lower_hz=data['lower'], observed_upper_hz=data['upper'])))
    fig.suptitle('Original group (left) and matches from other sessions (right)\n'
                 'Each curve averages 16–20 trials in Hz; no individual-trial shape normalization\n'
                 'Shading: descriptive 95% trial-bootstrap interval; independent scaling in Hz for each neuron', fontsize=15)
    fig.savefig(output/'trial_averaged_responses.png', dpi=150); plt.close(fig)
    pd.concat(trace_rows, ignore_index=True).to_csv(output/'averaged_response_curves.csv', index=False)

    fig, axes = plt.subplots(1, 3, figsize=(19, 11), gridspec_kw={'width_ratios': [1, 1, .6]}, layout='constrained')
    observed, predicted, labels = [], [], []
    for item in members.itertuples():
        data = curves_by_key[(item.scope, item.rank)]
        observed.append(shape(data['observed']))
        predicted.append(shape(data['reconstructed']))
        labels.append(f'{item.session}  A{item.animal}  U{item.unit_id}  {item.cell_type}/{item.region}  T{item.first_trial}–{item.last_trial}')
    for ax, values, title in zip(axes[:2], [observed, predicted], ['Observed trial-average shapes', 'Reconstructed trial-average shapes']):
        image = ax.imshow(values, aspect='auto', cmap='RdBu_r', vmin=-2.5, vmax=2.5,
                          extent=[times[0]-.05, times[-1]+.05, len(members)-.5, -.5])
        ax.axvline(0, color='.5', linewidth=.7)
        ax.set(title=title, xlabel='Time from bout onset (s)', yticks=np.arange(len(members)))
        ax.set_yticklabels(labels if ax is axes[0] else [], fontsize=8)
    axes[2].barh(np.arange(len(members)), members.latent_similarity, color=members.session.map(palette), height=.7)
    axes[2].set(ylim=(len(members)-.5, -.5), yticks=[], xlabel='Latent-trajectory cosine', title='Match strength / session color')
    position = 0
    for scope in scopes:
        for ax in axes:
            if position:
                ax.axhline(position-.5, color='black', linewidth=1.5)
        position += int(members.scope.eq(scope).sum())
    fig.colorbar(image, ax=axes[:2], shrink=.4, label='Z-score after trial averaging')
    fig.suptitle('Session and animal identity for every member\n'
                 'Rows: 6 original neurons → 12 unrestricted matches → 12 other-session matches\n'
                 'These are nearest-stretch neighborhoods; groups can overlap. Each row averages trials before shape normalization.', fontsize=14)
    fig.savefig(output/'averaged_shapes_with_provenance.png', dpi=165); plt.close(fig)
