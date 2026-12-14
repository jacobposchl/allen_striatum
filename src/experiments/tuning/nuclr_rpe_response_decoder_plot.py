"""Plots of held-out response decoding, without figure caption blocks."""
import numpy as np


def plot_umaps(cfg, color_percentile=98):
    """Recolor fixed UMAP coordinates by the observed decoder targets."""
    from pathlib import Path
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    if not 0 < color_percentile <= 100:
        raise ValueError('Color percentile must be in (0, 100]')
    output, run_dir = Path(cfg.output).resolve(), Path(cfg.run_dir)
    targets = pd.read_csv(output/'neuron_targets.csv')
    keys = ['recording_id', 'source_unit_row']
    fields = [f'{side}_{window}_hz' for window in cfg.windows for side in ['ipsi', 'contra']]
    values = targets[fields].to_numpy()
    if targets.duplicated(keys).any() or not np.isfinite(values).all():
        raise ValueError('Require unique neuron identities and finite response targets')
    limit = float(np.percentile(np.abs(values), color_percentile))
    if limit <= 0:
        raise ValueError('Response color range must be positive')
    norm = Normalize(-limit, limit, clip=True)
    frames = []
    for epoch in cfg.epochs:
        coords = pd.read_csv(run_dir/f'epoch_umaps/epoch_{epoch:04d}/neuron_coordinates.csv')
        frame = coords[keys+['umap_1', 'umap_2']].merge(targets[keys+fields], on=keys,
                                                       how='outer', validate='one_to_one', indicator=True)
        if not frame['_merge'].eq('both').all() or not np.isfinite(frame[['umap_1', 'umap_2']]).all().all():
            raise ValueError('Coordinates and response targets must match exactly')
        # Match drawing order across panels without preferentially displaying large effects.
        frame = frame.sort_values(keys).reset_index(drop=True)
        frame = frame.iloc[np.random.default_rng(0).permutation(len(frame))]
        frames.append(frame)
    for window in cfg.windows:
        fig, axes = plt.subplots(2, len(frames), figsize=(11, 9), squeeze=False, layout='constrained')
        for col, (epoch, frame) in enumerate(zip(cfg.epochs, frames)):
            for row, side in enumerate(['ipsi', 'contra']):
                ax = axes[row, col]
                dots = ax.scatter(frame.umap_1, frame.umap_2, c=frame[f'{side}_{window}_hz'],
                                  cmap='RdBu_r', norm=norm, s=17, linewidths=0)
                ax.set(title=f'Epoch {epoch} · {side.capitalize()}', xlabel='UMAP 1', ylabel='UMAP 2',
                       xticks=[], yticks=[])
                ax.set_aspect('equal', adjustable='box')
                ax.spines[['top', 'right']].set_visible(False)
        fig.colorbar(dots, ax=axes.ravel().tolist(), shrink=.8, aspect=35, extend='both',
                     label='Mean positive − negative RPE response (Hz)')
        fig.suptitle(f'NuCLR UMAP · {window.replace("_", "–")} after outcome', fontsize=18)
        path = output/f'umap_response_difference_{window}.png'
        fig.savefig(path, dpi=180, facecolor='white')
        plt.close(fig)
        print(f'Saved {path}', flush=True)
    print(f'Validated {len(targets)} neurons at each epoch. Shared color limits: ±{limit:.4f} Hz; '
          f'{np.sum(np.abs(values)>limit)}/{values.size} target values saturate the scale.', flush=True)


def plot(summary, predictions, folds, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = ['#777777', '#347FA3', '#CE7937']
    specs = [('rate_only', -1, 'Firing rate only'), ('nuclr', 10, 'NuCLR epoch 10'),
             ('nuclr', 50, 'NuCLR epoch 50')]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True, layout='constrained')
    for row, window in enumerate(['0_1s', '1_2s']):
        for col, side in enumerate(['ipsi', 'contra']):
            ax = axes[row, col]
            target = f'{side}_{window}'
            for k, (model, epoch, label) in enumerate(specs):
                selected = summary.loc[(summary.target == target) & (summary.model == model) & (summary.epoch == epoch)]
                values = [selected.loc[selected.scheme.eq(s), 'predictive_r2'].item() for s in ['session', 'animal']]
                ax.bar(np.arange(2)+(k-1)*.23, values, width=.22, color=colors[k], label=label)
            ax.axhline(0, color='#555555', lw=.8)
            ax.set_title(f'{side.capitalize()} · {window.replace("_", "–")} after outcome')
            ax.set_xticks([0, 1], ['Held-out session', 'Held-out animal'])
            ax.set_ylabel('Predictive R² vs training-mean baseline')
            ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle('Decoding mean positive − negative RPE firing response', fontsize=16)
    fig.savefig(output/'decoding_generalization.png', dpi=180)
    plt.close(fig)

    animals = sorted(predictions.animal.unique())
    palette = dict(zip(animals, plt.get_cmap('tab10').colors))
    for epoch in [10, 50]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 10), sharex=True, sharey=True, layout='constrained')
        selected = predictions.loc[predictions.model.eq('nuclr') & predictions.epoch.eq(epoch)
                                   & predictions.target.isin(['ipsi_0_1s', 'contra_0_1s'])]
        lower = min(selected.observed_hz.min(), selected.predicted_hz.min())
        upper = max(selected.observed_hz.max(), selected.predicted_hz.max())
        for row, scheme in enumerate(['session', 'animal']):
            for col, side in enumerate(['ipsi', 'contra']):
                ax = axes[row, col]
                frame = selected.loc[selected.scheme.eq(scheme) & selected.target.eq(f'{side}_0_1s')]
                for animal, group in frame.groupby('animal'):
                    ax.scatter(group.observed_hz, group.predicted_hz, s=12, alpha=.4,
                               color=palette[animal], label=animal, edgecolors='none')
                ax.plot([lower, upper], [lower, upper], color='#999999', ls='--', lw=.8)
                ax.axhline(0, color='#CCCCCC', lw=.6)
                ax.axvline(0, color='#CCCCCC', lw=.6)
                ax.set(title=f'{side.capitalize()} · held-out {scheme}',
                       xlabel='Observed response difference (Hz)', ylabel='Predicted response difference (Hz)')
                ax.spines[['top', 'right']].set_visible(False)
        axes[0, 0].legend(title='Animal', frameon=False, fontsize=9)
        fig.suptitle(f'NuCLR epoch {epoch} · 0–1 s after outcome', fontsize=17)
        fig.savefig(output/f'epoch_{epoch:04d}_held_out_predictions.png', dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True, layout='constrained')
    for row, side in enumerate(['ipsi', 'contra']):
        for col, scheme in enumerate(['session', 'animal']):
            ax = axes[row, col]
            subset = folds.loc[folds.scheme.eq(scheme) & folds.target.eq(f'{side}_0_1s')]
            groups = sorted(subset.held_out.unique())
            for k, (model, epoch, label) in enumerate(specs):
                values = subset.loc[subset.model.eq(model) & subset.epoch.eq(epoch)].set_index('held_out').loc[groups]
                ax.plot(np.arange(len(groups))+(k-1)*.16, values.predictive_r2, 'o', color=colors[k], label=label, ms=5)
            labels = [g if scheme == 'animal' else '\n'.join(g.split('_')[:2]) for g in groups]
            ax.set_xticks(range(len(groups)), labels, rotation=60 if scheme == 'session' else 0,
                          ha='right' if scheme == 'session' else 'center', fontsize=8)
            ax.set(title=f'{side.capitalize()} · held-out {scheme}', ylabel='Predictive R² vs training-mean baseline')
            ax.axhline(0, color='#999999', lw=.8)
            ax.spines[['top', 'right']].set_visible(False)
    axes[0, 1].legend(frameon=False, fontsize=9)
    fig.suptitle('Generalization to each held-out group · 0–1 s after outcome', fontsize=17)
    fig.savefig(output/'individual_group_generalization.png', dpi=180)
    plt.close(fig)
