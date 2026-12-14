"""Before/after maps and quantitative controls for firing-rate residualization."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np

from src.embeddings.rate_residual_diagnostic import STAGES


def plot_maps(frame, maps, model, output, session_effect=False):
    fields = [('animal', 'Animal'), ('session_label', 'Session'), ('label', 'Cell type'),
              ('sampled_firing_rate_hz', 'Firing rate')]
    palettes = {
        'animal': dict(zip(sorted(frame.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E'])),
        'session_label': dict(zip(frame.session_label.drop_duplicates(), plt.get_cmap('tab20').colors)),
        'label': {'Unlabeled': '#C8CDD3', 'D1': '#2378B5', 'D2': '#E58928'},
    }
    fig, axes = plt.subplots(len(maps), 4, figsize=(22, 14))
    order = np.random.default_rng(0).permutation(len(frame))
    for row, (stage, xy) in enumerate(maps.items()):
        for col, (field, title) in enumerate(fields):
            ax = axes[row, col]
            index = order
            if field == 'label':
                index = np.r_[order[frame.label.to_numpy()[order] == 'Unlabeled'],
                              order[frame.label.to_numpy()[order] != 'Unlabeled']]
            points = frame.iloc[index]
            if field in palettes:
                colors = points[field].map(palettes[field])
                ax.scatter(*xy[index].T, c=colors, s=12, alpha=.85, linewidths=0)
            else:
                dots = ax.scatter(*xy[index].T, c=points[field], s=12, alpha=.85, linewidths=0,
                                  norm=LogNorm(frame[field].min(), frame[field].max()), cmap='viridis')
                bar = fig.colorbar(dots, ax=ax, fraction=.04, pad=.025)
                ticks = [v for v in [1, 2, 5, 10, 20, 50, 100] if frame[field].min() <= v <= frame[field].max()]
                bar.set_ticks(ticks, labels=[str(v) for v in ticks])
                bar.minorticks_off()
                bar.set_label('Observed Hz; log scale')
            ax.set(title=f'{stage} · {title}', xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
            ax.spines[['top', 'right']].set_visible(False)
    for col, (field, _) in enumerate(fields[:3]):
        handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5,
                          label='Untagged' if label == 'Unlabeled' else label)
                   for label, color in palettes[field].items()]
        axes[-1, col].legend(handles=handles, loc='upper left', bbox_to_anchor=(0, -.12),
                             ncol=2 if field == 'session_label' else 3, frameon=False, fontsize=8)
    effect_label = 'session offsets' if session_effect else 'the firing-rate-predicted component'
    fig.suptitle(f'{model} nuCLR · subtracting {effect_label}',
                 fontsize=21, weight='bold', y=.98)
    fig.text(.5, .947, f'{len(frame):,} neurons · 10 sessions · 4 animals · frozen 10-epoch model · April 8 excluded',
             ha='center', fontsize=12)
    description = ('Session residual: subtract the mean embedding of each session. Session + rate: joint OLS on session indicators and a cubic log-rate spline.\n'
                   'Fits use this cohort; group means become zero by construction. Session-associated biology can also be removed; nonlinear session information may remain.\n'
                   if session_effect else
                   'Common regression across neurons: log10 Hz → each 128D embedding coordinate; no session/animal covariates.\n'
                   'Linear: intercept + log10 Hz. Spline: cubic with 6 quantile knots. Fits use this cohort; subtraction can remove rate-correlated biology.\n')
    fig.text(.04, .025, description +
             'Separate cosine UMAPs: 15 neighbors, min_dist 0.1, seed 0. Map positions are not aligned; clustering metrics use all 128 dimensions.',
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.04, right=.97, top=.91, bottom=.22, wspace=.22, hspace=.30)
    prefix = 'session' if session_effect else 'rate'
    fig.savefig(output/f'{model.lower()}_{prefix}_residual_umaps.png', dpi=160, facecolor='white')
    plt.close(fig)


def plot_summary(metrics, retrieval, output):
    colors = ['#365C99', '#929DAA', '#D39C31', '#27877E']
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, model in enumerate(['Original', 'Rate-matched']):
        for col, group in enumerate(['rate_quintile', 'session']):
            table = metrics.query('model == @model and distance == "cosine" and grouping == @group').set_index('stage').loc[list(STAGES)]
            values = table.same_fraction.to_numpy()*100
            ax = axes[row, col]
            ax.bar(range(4), values, color=colors)
            ax.axhline(table.chance_fraction.iloc[0]*100, ls='--', c='#667788', label='Chance')
            for i, value in enumerate(values):
                ax.text(i, value+1, f'{value:.1f}', ha='center', fontsize=10)
            ax.set(title=f'{model} · '+('Same-rate neighbors' if col == 0 else 'Same-session neighbors'),
                   ylabel='Neighbors (%)', ylim=(0, max(65, values.max()+10)))
            ax.legend(frameon=False, fontsize=9)
        ax = axes[row, 2]
        table = retrieval.query('model == @model').set_index('stage').loc[list(STAGES)]
        values = table.all_accuracy.to_numpy()*100
        ax.bar(range(4), values, color=colors)
        ax.axhline(table.all_chance.iloc[0]*100, ls='--', c='#667788', label='Chance')
        for i, value in enumerate(values):
            ax.text(i, value+.3, f'{value:.1f}', ha='center', fontsize=10)
        ax.set(title=f'{model} · Neuron matching', ylabel='Correct matches (%)', ylim=(0, max(20, values.max()+3)))
        ax.legend(frameon=False, fontsize=9)
        for ax in axes[row]:
            ax.set_xticks(range(4), ['Raw', 'Centered', 'Linear', 'Spline'])
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Does removing the rate-predicted component remove session grouping?', fontsize=18, weight='bold')
    fig.text(.055, .025,
             'Neighbors: full 128D pre-projector neuron means, cosine, k=15; rate quintiles contain equal neuron counts.\n'
             'Matching: same neuron across non-overlapping 20 s windows, all within-recording candidates; 12 pairs/recording, both directions.\n'
             'Matching uses pre-projector embeddings (different from earlier projector scores). Both windows receive the same rate-informed correction.\n'
             'Descriptive training-cohort analysis; no encoder retraining. Centering-only controls for changing the origin of cosine distances.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.055, right=.98, top=.90, bottom=.19, wspace=.25, hspace=.35)
    fig.savefig(output/'rate_residual_diagnostic.png', dpi=180, facecolor='white')
    plt.close(fig)
