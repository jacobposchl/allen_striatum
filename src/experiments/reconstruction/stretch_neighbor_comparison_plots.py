"""Paired geometry comparison and the original group's labeled neighbors."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.reconstruction.stretch_neighbor_comparison import normalize


def plot_results(cfg, frame, observed, predicted, metrics, reference, selections, output):
    methods = ['Residual latent', 'Reconstructed shape', 'Random']
    colors = ['#7756a5', '#24869a', '#a2a9af']
    population = metrics[metrics['query'].ne('Reference group')]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout='constrained')
    for row, scope in enumerate(['Unrestricted', 'Cross-session']):
        for col, (field, title) in enumerate([
                ('median_observed_shape_r', 'Do neighboring stretches share averaged observed shape?'),
                ('median_window_gain', 'Does the chosen stretch improve on this neuron’s other windows?')]):
            ax = axes[row, col]
            for position, (method, color) in enumerate(zip(methods, colors)):
                subset = population[(population.scope == scope) & (population.method == method)]
                data = subset[field].to_numpy()
                ax.boxplot([data], positions=[position], widths=.5, showfliers=False, patch_artist=True,
                           boxprops={'facecolor':color, 'alpha':.5}, medianprops={'color':'black'})
                session = subset.groupby('anchor_session')[field].median()
                ax.scatter(np.linspace(position-.17, position+.17, len(session)), session, color=color, s=22, zorder=3)
                ax.text(position, 1.01 if col == 0 else .5, f'median {np.nanmedian(data):.2f}', ha='center', fontsize=10)
            ax.axhline(0, color='.6', linestyle='--', linewidth=1)
            ax.set(xticks=range(3), xticklabels=methods, title=f'{scope}\n{title}',
                   ylabel='Median observed shape correlation' if col == 0 else 'Selected − other-window shape correlation',
                   ylim=(-1, 1.1) if col == 0 else (-.65, .6))
    fig.suptitle(f'Fixed session + firing-rate correction · {population["query"].nunique()} anchors across 11 sessions\n'
                 'Same 20-trial averages; ten distinct donors (random: ten sets) · points: anchor-session medians', fontsize=16)
    fig.savefig(output/'neighbor_geometry_comparison.png', dpi=170); plt.close(fig)

    session_summary = population.groupby(['scope','method','anchor_session'])[
        ['median_observed_shape_r','median_window_gain','same_session_fraction','same_animal_fraction']].median()
    session_summary.to_csv(output/'session_summary.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for ax, field, scope in zip(axes, ['same_session_fraction','same_animal_fraction'], ['Unrestricted','Cross-session']):
        for position, (method, color) in enumerate(zip(methods, colors)):
            data = population[(population.scope == scope) & (population.method == method)][field]
            ax.bar(position, data.median(), color=color, alpha=.8)
            ax.text(position, data.median()+.02, f'{data.median():.0%}', ha='center')
        ax.set(xticks=range(3), xticklabels=methods, ylim=(0,1.12), ylabel='Median fraction of ten neighbors',
               title='Same session · unrestricted search' if field == 'same_session_fraction' else 'Same animal · cross-session search')
    fig.suptitle('Where the neighbors come from', fontsize=16)
    fig.savefig(output/'neighbor_provenance.png', dpi=170); plt.close(fig)

    times = -.5+(np.arange(observed.shape[1])+.5)*.1
    reference_raw = normalize(normalize(observed[reference], center=True).mean(0))
    reference_prediction = normalize(normalize(predicted[reference], center=True).mean(0))
    # Display shape z-scores: unit norm multiplied by sqrt(number of response bins).
    scale = np.sqrt(len(times))
    fig, axes = plt.subplots(2, 2, figsize=(17, 11), layout='constrained')
    for row, method in enumerate(methods[:2]):
        selected = selections[('Cross-session', method)]
        labels = ['Original group · December 12']+[f'{frame.session.iloc[i]}  A{frame.animal.iloc[i]}  U{frame.unit_id.iloc[i]}  '
                  f'{frame.cell_type.iloc[i]}/{frame.region.iloc[i]}  T{frame.first_trial.iloc[i]}–{frame.last_trial.iloc[i]}' for i in selected]
        for col, (curves, anchor, title) in enumerate([(observed, reference_raw, 'Observed trial averages'),
                                                     (predicted, reference_prediction, 'Reconstructed trial averages')]):
            values = np.vstack((anchor, normalize(curves[selected], center=True)))*scale
            ax = axes[row, col]
            image = ax.imshow(values, aspect='auto', cmap='RdBu_r', vmin=-2.5, vmax=2.5,
                extent=[times[0]-.05,times[-1]+.05,len(values)-.5,-.5])
            ax.axhline(.5, color='black', linewidth=1.5)
            ax.axvline(0,color='.6',linewidth=.7)
            ax.set(yticks=np.arange(len(values)), yticklabels=labels if col == 0 else [], xlabel='Time from bout onset (s)',
                   title=f'{method} neighbors · {title}')
            ax.tick_params(axis='y', labelsize=8)
    fig.colorbar(image, ax=axes[:,1], shrink=.5, label='Shape z-score after trial averaging')
    fig.suptitle('Original six-neuron group: two ways to choose matches from other sessions\n'
                 'Top row: frozen original residual-latent cosine · bottom row: reconstructed-shape cosine', fontsize=15)
    fig.savefig(output/'reference_cross_session_shapes.png', dpi=165); plt.close(fig)

    reference_metrics = metrics[metrics['query'].eq('Reference group')]
    reference_metrics.to_csv(output/'reference_summary.csv', index=False)
    members = pd.read_csv(output/'reference_group_members.csv')
    pd.crosstab([members.scope,members.method],members.session).to_csv(output/'reference_session_counts.csv')
    pd.crosstab([members.scope,members.method],members.animal).to_csv(output/'reference_animal_counts.csv')
    pd.crosstab([members.scope,members.method],members.cell_type).to_csv(output/'reference_cell_type_counts.csv')
