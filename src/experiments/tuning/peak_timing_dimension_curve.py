"""Predict bout-relative peak timing from increasing numbers of PCA axes."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA


def purged_training(frame, candidate, held_out, radius):
    """Exclude training centers whose same-condition response windows overlap held-out ones."""
    train = np.asarray(candidate, bool).copy()
    for condition in frame.condition.unique():
        same = frame.condition.eq(condition).to_numpy()
        test_ranks = frame.loc[same & held_out, 'condition_trial'].unique().astype(int)
        forbidden = np.unique((test_ranks[:, None] + np.arange(-radius, radius + 1)).ravel())
        train &= ~(same & frame.condition_trial.isin(forbidden).to_numpy())
    return train & ~held_out


def fit_projection(vectors, train):
    pca = PCA(n_components=vectors.shape[1], svd_solver='full').fit(vectors[train])
    scale = np.sqrt(pca.explained_variance_)
    if (scale < 1e-12).any():
        raise ValueError('Degenerate PCA axis: cannot standardize regression predictors')
    return pca.transform(vectors) / scale, pca.explained_variance_ratio_


def moments(scores, target, train, valid):
    train = train & np.isfinite(target)
    valid = valid & np.isfinite(target)
    x, y = scores[train], target[train]
    mean_x, mean_y = x.mean(0), y.mean()
    x, y = x - mean_x, y - mean_y
    v, w = scores[valid] - mean_x, target[valid] - mean_y
    return dict(gram=x.T @ x / len(x), cross=x.T @ y / len(x),
                validation_gram=v.T @ v, validation_cross=v.T @ w,
                validation_total=w @ w, count=len(w), mean_x=mean_x, mean_y=mean_y)


def ridge_coefficients(stats, count, alphas):
    values, vectors = np.linalg.eigh(stats['gram'][:count, :count])
    denominator = np.maximum(values, 0)[:, None] + np.asarray(alphas)[None, :]
    weights = vectors.T @ stats['cross'][:count]
    scaled = np.divide(weights[:, None], denominator, out=np.zeros_like(denominator), where=denominator > 1e-12)
    return vectors @ scaled


def validation_errors(stats, count, coefficients):
    errors = (stats['validation_total'] - 2 * stats['validation_cross'][:count] @ coefficients
              + np.sum(coefficients * (stats['validation_gram'][:count, :count] @ coefficients), axis=0))
    return np.maximum(errors, 0)


def run(cfg):
    source, geometry, output = Path(cfg.source), Path(cfg.geometry_source), Path(cfg.output)
    frame = pd.read_csv(geometry / 'pooled_coordinates_and_peak_colors.csv')
    geometry_cfg = OmegaConf.load(geometry / 'config.yaml')
    if Path(geometry_cfg.source).resolve() != source.resolve():
        raise ValueError('Geometry and embedding sources differ')
    if frame.condition_trial.isna().any() or frame.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Expected unique points with mapped timing trials')
    with np.load(source / 'cache/cue_embeddings.npz') as cache:
        ui = pd.Index(cache['unit_id']).get_indexer(frame.unit_id)
        ti = pd.Index(cache['stored_trial_index']).get_indexer(frame.stored_trial_index)
        if (ui < 0).any() or (ti < 0).any():
            raise ValueError('Embedding identity mapping failed')
        np.testing.assert_array_equal(cache['phase_counts'][ti, ui].sum(-1), frame.cue_window_spike_count)
        vectors = cache['embedding'][ti, ui].astype(float)
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (norm <= 0).any():
        raise ValueError('Invalid embeddings')
    vectors /= norm
    timing_cfg = OmegaConf.load(Path(cfg.timing_source) / 'config.yaml')
    radius = int(timing_cfg.rolling_trials) - 1
    dimensions = np.array(cfg.dimensions, dtype=int)
    alphas = np.array(cfg.ridge_alphas, dtype=float)
    if (np.diff(dimensions) <= 0).any() or dimensions[0] < 1 or dimensions[-1] > vectors.shape[1]:
        raise ValueError('Invalid PCA axis counts')
    trial_table = frame[['stored_trial_index', 'cue_time_s']].drop_duplicates().sort_values('cue_time_s')
    blocks = np.array_split(trial_table.stored_trial_index.to_numpy(), int(cfg.outer_folds))
    fold_assignment = np.full(len(frame), -1, int)
    events = ['onset', 'offset']
    predictions = np.full((2, len(frame), len(dimensions)), np.nan)
    condition_predictions = np.full((2, len(frame)), np.nan)
    details, variance_rows = [], []
    for fold, test_ids in enumerate(blocks):
        test = frame.stored_trial_index.isin(test_ids).to_numpy()
        train = purged_training(frame, ~test, test, radius)
        fold_assignment[test] = fold
        if np.any(train & test):
            raise AssertionError('Overlapping train/test points')
        available = trial_table[trial_table.stored_trial_index.isin(frame.loc[train, 'stored_trial_index'])]
        inner_blocks = np.array_split(available.stored_trial_index.to_numpy(), int(cfg.inner_folds))
        errors = np.zeros((2, len(dimensions), len(alphas)))
        for inner_ids in inner_blocks:
            validation = train & frame.stored_trial_index.isin(inner_ids).to_numpy()
            inner_train = purged_training(frame, train & ~validation, validation, radius)
            scores, _ = fit_projection(vectors, inner_train)
            for e, event in enumerate(events):
                stats = moments(scores, frame[f'{event}_peak_s'].to_numpy(), inner_train, validation)
                for k, count in enumerate(dimensions):
                    coefficients = ridge_coefficients(stats, count, alphas)
                    errors[e, k] += validation_errors(stats, count, coefficients)
        best = np.argmin(errors, axis=2)
        scores, ratios = fit_projection(vectors, train)
        variance_rows.extend(dict(fold=fold + 1, axes=int(count),
                                  embedding_variance=float(ratios[:count].sum())) for count in dimensions)
        for e, event in enumerate(events):
            target = frame[f'{event}_peak_s'].to_numpy()
            stats = moments(scores, target, train, test)
            usable_test = test & np.isfinite(target)
            for k, count in enumerate(dimensions):
                alpha = alphas[best[e, k]]
                coefficients = ridge_coefficients(stats, count, [alpha])[:, 0]
                predicted = stats['mean_y'] + (scores[test, :count] - stats['mean_x'][:count]) @ coefficients
                predictions[e, test, k] = predicted
                actual = target[usable_test]
                residual = target[test] - predicted
                sse = np.nansum(residual ** 2)
                total = np.sum((actual - actual.mean()) ** 2)
                details.append(dict(fold=fold + 1, event=event, axes=int(count), alpha=alpha,
                                    r2=1 - sse / total, sse=sse, target_sum_squares=total,
                                    train_points=int((train & np.isfinite(target)).sum()),
                                    test_points=len(actual), test_trials=len(test_ids),
                                    purged_points=int((~train & ~test).sum())))
            for condition in frame.condition.unique():
                same = frame.condition.eq(condition).to_numpy()
                reference = np.nanmean(target[train & same])
                condition_predictions[e, test & same] = reference
        print(f'Outer fold {fold + 1}/{len(blocks)} complete; {len(test_ids)} held-out trials', flush=True)
    if (fold_assignment < 0).any() or not np.isfinite(predictions).all() or not np.isfinite(condition_predictions).all():
        raise ValueError('Incomplete out-of-fold predictions')
    summary = []
    for e, event in enumerate(events):
        target = frame[f'{event}_peak_s'].to_numpy()
        valid = np.isfinite(target)
        total = np.sum((target[valid] - target[valid].mean()) ** 2)
        baseline_sse = np.sum((target[valid] - condition_predictions[e, valid]) ** 2)
        for k, count in enumerate(dimensions):
            sse = np.sum((target[valid] - predictions[e, valid, k]) ** 2)
            summary.append(dict(event=event, axes=int(count), r2=1 - sse / total,
                                rmse_ms=1000 * np.sqrt(sse / valid.sum()),
                                condition_baseline_r2=1 - baseline_sse / total,
                                relative_error_reduction_vs_condition=1 - sse / baseline_sse,
                                points=int(valid.sum())))
    summary = pd.DataFrame(summary)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / 'variance_explained_by_dimensions.csv', index=False)
    pd.DataFrame(details).to_csv(output / 'fold_results.csv', index=False)
    pd.DataFrame(variance_rows).to_csv(output / 'embedding_variance_by_dimensions.csv', index=False)
    saved = frame[['unit_id', 'stored_trial_index', 'condition', 'condition_trial', 'cue_time_s',
                   'onset_peak_s', 'offset_peak_s']].copy()
    saved['test_fold'] = fold_assignment + 1
    for e, event in enumerate(events):
        saved[f'{event}_prediction_all_axes_s'] = predictions[e, :, -1]
        saved[f'{event}_condition_prediction_s'] = condition_predictions[e]
    saved.to_csv(output / 'held_out_predictions_all_axes.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    plot(summary, output, cfg)
    (output / 'methods.txt').write_text(
        f'Embedding source: {source}\nMatched point/target source: {geometry}\n'
        f'{len(frame)} pooled active neuron-trial points across {len(trial_table)} retained trials. '
        'Target: existing five-trial within-choice/outcome peak latency relative to bout onset or offset. '
        'Boundary peaks retained; undefined targets omitted separately per event. Inputs are individual '
        '128D cue-window embeddings normalized to unit length, as in the preceding PCA. No neuron ID, '
        'trial time or choice/outcome predictors are included in the embedding readout.\n'
        f'{cfg.outer_folds} outer folds hold out contiguous chronological blocks of whole trials, keeping '
        'all neurons from a trial together. For each held-out condition-trial center, exclude training '
        f'centers within +/-{radius} positions in that condition, preventing overlap of their centered '
        'five-trial response windows. Apply the same purge inside each outer training set for '
        f'{cfg.inner_folds}-fold chronological inner validation. PCA is independently fit on the '
        'training rows for every inner and outer split. Leading PCs are ordered by training embedding '
        'variance, then scaled by their training SD for ridge regularization. Event-specific regression '
        'centering and intercepts use only training rows with defined targets.\n'
        f'Ridge alpha candidates: {list(cfg.ridge_alphas)}; objective mean squared training error + '
        'alpha * squared coefficient norm. Select alpha separately per event, axis count and outer '
        'fold using total inner validation squared error. Test data never select PCA axes or alpha. '
        'Fit one common linear readout across trial types and neurons for each target.\n'
        'Report pooled out-of-fold R2 = 1 - total held-out squared error / total target variation '
        'about the pooled target mean, not squared correlation or training R2. Negative values '
        'are retained. Dashed condition-only baselines predict the corresponding choice/outcome '
        'training mean in each outer fold. Baseline is a comparison, not a covariate adjustment. '
        'Rows are weighted equally; no independent-pair or independent-trial significance tests. '
        'The dimension curve is descriptive: choosing its apparent maximum would require a new '
        'held-out evaluation for an unbiased selected-model score. All-128 performance is a fixed endpoint.\n'
        'Evaluation concerns a linear readout on held-out trials of the same recording and neurons, '
        'not unseen-neuron or unseen-session generalization. NuCLR was already trained on this recording; '
        'only PCA and the supervised readout are held out here. Embeddings and targets derive from '
        'overlapping spike data, and targets are smoothed; this assesses representation of observed '
        'peak timing, not prediction of independent future behavior.\n')
    print(summary[summary['axes'].isin([1, 2, 8, 16, 32, 64, 128])].to_string(index=False), flush=True)


def plot(summary, output, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, ax = plt.subplots(figsize=(11, 7))
    colors = {'onset': '#0072b2', 'offset': '#d55e00'}
    for event, color in colors.items():
        part = summary[summary.event.eq(event)]
        ax.plot(part['axes'], part.r2, color=color, marker='o', markersize=4, lw=2,
                label=f'Bout {event}: embedding readout')
        baseline = part.condition_baseline_r2.iloc[0]
        ax.axhline(baseline, color=color, ls='--', alpha=.65, lw=1.2,
                   label=f'{event.title()}: choice/outcome-only baseline')
        last = part.iloc[-1]
        ax.annotate(f'{last.r2:.1%}', (last['axes'], last.r2), xytext=(8, 0),
                    textcoords='offset points', va='center', color=color, fontsize=11)
    ax.axhline(0, color='#777', lw=.8)
    ax.set(xlabel='Number of leading PCA axes used', ylabel='Held-out peak-timing variance explained (R²)',
           xlim=(0, 143), xticks=[1, 8, 16, 32, 48, 64, 96, 128])
    lower = min(-.02, summary.r2.min() - .02, summary.condition_baseline_r2.min() - .02)
    upper = max(.20, np.ceil(summary.r2.max() * 10) / 10 + .02)
    ax.set_ylim(lower, upper)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y', alpha=.18)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc='best')
    fig.suptitle('December 10 · How much peak timing do embedding directions capture?', fontsize=16, y=.97)
    ax.set_title('All trial types pooled · Blocked trial cross-validation · Overlapping response windows excluded', fontsize=10, pad=15)
    fig.text(.12, .025, 'Linear ridge readout; PCA and regularization fitted within training folds.\n'
             'Colors/targets use the existing five-trial peak estimates; this is target variance, not embedding variance.', fontsize=9)
    fig.tight_layout(rect=[0, .075, .98, .94])
    fig.savefig(output / 'peak_timing_variance_vs_dimensions.png', dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
