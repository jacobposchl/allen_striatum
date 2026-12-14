"""Weighted PLS direction curves with grouped out-of-fold prediction."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedKFold


TARGETS = [
    ('window_rate_hz', 'Firing rate (Hz)', 'trial'),
    ('recording_minute', 'Recording time', 'trial'),
    ('cell_type', 'Recorded cell label', 'neuron'),
    ('region', 'Brain region: CP / ACB', 'neuron'),
    ('ccf_ml_mm', 'Medial–lateral CCF', 'neuron'),
    ('ccf_ap_mm', 'Anterior–posterior CCF', 'neuron'),
    ('ccf_dv_mm', 'Dorsal–ventral CCF', 'neuron'),
]


def group_weights(groups):
    """Give each neuron or trial equal total weight, regardless of row count."""
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def statistics(x, y, weights):
    weights = weights / weights.sum()
    xm, ym = weights @ x, weights @ y
    centered = x - xm
    scale = np.sqrt(weights @ (centered * centered))
    scale = np.maximum(scale, 1e-12)
    centered /= scale
    return dict(x_mean=xm, x_scale=scale, y_mean=ym,
                gram=centered.T @ (weights[:, None] * centered),
                cross=centered.T @ (weights[:, None] * (y - ym)))


def pls_directions(stats, components):
    """Regression-mode PLS from weighted covariance, avoiding repeated large deflations.

    Each weight maximizes residual X/Y covariance. PLS scores are orthogonal
    under the training weights; their directions need not be Euclidean-orthogonal.
    """
    gram, cross = stats['gram'].copy(), stats['cross'].copy()
    rotations, loadings, yloadings = [], [], []
    for _ in range(components):
        w = np.linalg.svd(cross, full_matrices=False)[0][:, 0]
        variance = float(w @ gram @ w)
        if variance <= 1e-12 or np.linalg.norm(cross) <= 1e-14:
            raise ValueError(f'PLS exhausted after {len(rotations)} supported components')
        p, q = gram @ w / variance, cross.T @ w / variance
        r = w.copy()
        if rotations:
            r -= np.column_stack(rotations) @ (np.column_stack(loadings).T @ w)
        rotations.append(r)
        loadings.append(p)
        yloadings.append(q)
        gram -= variance * np.outer(p, p)
        gram = (gram + gram.T) / 2
        cross -= variance * np.outer(p, q)
    return np.column_stack(rotations), np.column_stack(yloadings)


def ridge_coefficient(stats, fraction):
    alpha = float(fraction) * np.trace(stats['gram']) / len(stats['gram'])
    return np.linalg.solve(stats['gram'] + alpha * np.eye(len(stats['gram'])), stats['cross'])


def splits(frame, allowed, kind, folds, seed, gap_s):
    """Keep complete neurons or chronological trial blocks out of training."""
    part = frame.iloc[allowed]
    key = 'unit_id' if kind == 'neuron' else 'stored_trial_index'
    if kind == 'neuron':
        groups = part.drop_duplicates(key).sort_values(key)
        strata = groups.region + '/' + groups.cell_type
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        held_out = [groups.iloc[test][key].to_numpy() for _, test in splitter.split(groups, strata)]
    else:
        groups = part.drop_duplicates(key).sort_values('cue_time_s')
        held_out = np.array_split(groups[key].to_numpy(), folds)
    for test_groups in held_out:
        test_mask = part[key].isin(test_groups).to_numpy()
        train_mask = ~test_mask
        if kind == 'trial':
            times = part.cue_time_s.to_numpy()
            low, high = times[test_mask].min(), times[test_mask].max()
            train_mask &= (times < low - gap_s) | (times > high + gap_s)
        train, test = allowed[train_mask], allowed[test_mask]
        if not len(train) or not len(test):
            raise ValueError('Empty training or testing split')
        assert not set(frame.iloc[train][key]) & set(frame.iloc[test][key])
        yield train, test


def select_ridge(x, y, frame, allowed, kind, cfg):
    errors = np.zeros(len(cfg.ridge_fractions))
    key = 'unit_id' if kind == 'neuron' else 'stored_trial_index'
    for train, test in splits(frame, allowed, kind, int(cfg.inner_folds), int(cfg.seed) + 1, float(cfg.trial_gap_s)):
        stats = statistics(x[train], y[train], group_weights(frame.iloc[train][key]))
        test_x = (x[test] - stats['x_mean']) / stats['x_scale']
        weights = group_weights(frame.iloc[test][key])
        for index, fraction in enumerate(cfg.ridge_fractions):
            prediction = test_x @ ridge_coefficient(stats, fraction) + stats['y_mean']
            errors[index] += np.sum(weights[:, None] * (y[test] - prediction) ** 2)
    return float(cfg.ridge_fractions[int(np.argmin(errors))])


def score_curves(y, prediction, weights, clusters, draws, seed):
    """Weighted out-of-fold R²; bootstrap complete independent scoring groups."""
    _, cluster_index = np.unique(clusters, return_inverse=True)
    n = cluster_index.max() + 1
    mass = np.bincount(cluster_index, weights=weights)
    sums = np.column_stack([np.bincount(cluster_index, weights=weights * y[:, j]) for j in range(y.shape[1])])
    squares = np.bincount(cluster_index, weights=weights * (y * y).sum(1))
    errors = np.column_stack([np.bincount(cluster_index, weights=weights * ((y - prediction[:, j]) ** 2).sum(1))
                             for j in range(prediction.shape[1])])
    total = squares.sum() - np.sum(sums.sum(0) ** 2) / mass.sum()
    if total <= 0:
        raise ValueError('Target has no scoring variance')
    score = 1 - errors.sum(0) / total
    sampled = np.random.default_rng(seed).integers(n, size=(draws, n))
    bootstrap_total = squares[sampled].sum(1) - (sums[sampled].sum(1) ** 2).sum(1) / mass[sampled].sum(1)
    boot = 1 - errors[sampled].sum(1) / bootstrap_total[:, None]
    low, high = np.quantile(boot, [.025, .975], axis=0)
    return score, low, high


def draw_curve(ax, rows, title, kind, categorical, cell_label=False):
    curve = rows.loc[rows.method.eq('PLS')]
    ridge = rows.loc[rows.method.eq('ridge')].iloc[0]
    ax.fill_between(curve.components, 100 * curve.ci_low, 100 * curve.ci_high, color='#0072b2', alpha=.15)
    ax.plot(curve.components, 100 * curve.r2, '-o', color='#0072b2', markersize=4,
            label='Separate supervised PLS axes')
    axis_label = '≤2 category axes' if cell_label else 'one prediction axis'
    ax.axhline(100 * ridge.r2, color='#d55e00', ls='--', label=f'Full ridge readout ({axis_label})')
    ax.axhline(0, color='#555555', lw=.8)
    ax.set(title=f'{title}\nHeld-out {"neurons" if kind == "neuron" else "trial blocks"}',
           xlabel='Number of PLS directions', ylabel='Out-of-fold variance explained (%)',
           xticks=[0, 1, 4, 8, 16, 24, 32], xlim=(-.5, 32.5))
    if categorical:
        ax.text(.98, .03, 'Category-indicator R²', transform=ax.transAxes, ha='right', fontsize=9, color='#555555')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.15)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    cache_dir = output / 'cache'
    cache_dir.mkdir(exist_ok=True)
    frame = pd.read_csv(source / 'joint_conditions/metadata/trial_umap_metadata.csv')
    if frame.duplicated(['unit_id', 'stored_trial_index']).any() or not frame.cue_window_spike_count.gt(0).all():
        raise ValueError('Expected unique nonzero-spike neuron–trial points')
    with np.load(source / 'cache/cue_embeddings.npz') as cached:
        ui = pd.Series(np.arange(len(cached['unit_id'])), index=cached['unit_id']).loc[frame.unit_id].to_numpy()
        ti = pd.Series(np.arange(len(cached['stored_trial_index'])), index=cached['stored_trial_index']).loc[frame.stored_trial_index].to_numpy()
        np.testing.assert_array_equal(frame.cue_window_spike_count, cached['phase_counts'][ti, ui].sum(-1))
        x = cached['embedding'][ti, ui].astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite embedding features')
    components = np.asarray(cfg.components, dtype=int)
    max_components = int(components.max())
    if components[0] != 0 or not np.all(np.diff(components) > 0) or max_components >= x.shape[1]:
        raise ValueError('Components must start at zero and increase below the feature count')
    saved = OmegaConf.load(source / 'config.yaml')
    cfg.checkpoint_identity = saved.checkpoint_identity
    cfg.method = 'Separate weighted PLS regression per target; training-only centering/scaling/axes'
    cfg.metrics = 'Weighted out-of-fold R2; one-hot indicator R2 for categorical labels'
    OmegaConf.save(cfg, output / 'config.yaml')
    result_rows, fold_rows = [], []
    row_index = np.arange(len(frame))
    trial_order = frame.drop_duplicates('stored_trial_index').sort_values('cue_time_s').stored_trial_index.to_numpy()
    block_lookup = {trial: block for block, members in enumerate(np.array_split(trial_order, int(cfg.bootstrap_blocks)))
                    for trial in members}
    categories = {'region': ['CP', 'ACB'], 'cell_type': ['D1', 'D2', 'Unlabeled']}
    for target_index, (field, title, kind) in enumerate(TARGETS):
        if field in categories:
            names = categories[field]
            if not frame[field].isin(names).all():
                raise ValueError(f'Unexpected {field} labels')
            # Binary region uses a single indicator; three cell labels use one-hot vectors.
            output_names = names[1:] if len(names) == 2 else names
            y = np.column_stack([frame[field].eq(name).to_numpy(float) for name in output_names])
        else:
            output_names = [field]
            y = frame[[field]].to_numpy(float)
        if not np.isfinite(y).all():
            raise ValueError(f'Missing target values for {field}')
        key = 'unit_id' if kind == 'neuron' else 'stored_trial_index'
        prediction = np.full((len(frame), len(components) + 1, y.shape[1]), np.nan)
        folds = np.full(len(frame), -1)
        for fold, (train, test) in enumerate(splits(frame, row_index, kind, int(cfg.folds), int(cfg.seed), float(cfg.trial_gap_s))):
            fraction = select_ridge(x, y, frame, train, kind, cfg)
            stats = statistics(x[train], y[train], group_weights(frame.iloc[train][key]))
            rotations, loadings = pls_directions(stats, max_components)
            test_x = (x[test] - stats['x_mean']) / stats['x_scale']
            scores = test_x @ rotations
            contributions = scores[:, :, None] * loadings.T[None]
            cumulative = np.cumsum(contributions, axis=1)
            for index, count in enumerate(components):
                prediction[test, index] = stats['y_mean'] if count == 0 else cumulative[:, count - 1] + stats['y_mean']
            prediction[test, -1] = test_x @ ridge_coefficient(stats, fraction) + stats['y_mean']
            assert (folds[test] == -1).all()
            folds[test] = fold
            fold_rows.append(dict(target=field, fold=fold, training_points=len(train), testing_points=len(test),
                                  ridge_fraction=fraction, train_groups=frame.iloc[train][key].nunique(),
                                  test_groups=frame.iloc[test][key].nunique()))
            print(f'{field}: fold {fold + 1}/{cfg.folds} complete; ridge fraction={fraction:g}', flush=True)
        if not np.isfinite(prediction).all() or (folds < 0).any():
            raise ValueError('Incomplete out-of-fold predictions')
        clusters = frame.unit_id.to_numpy() if kind == 'neuron' else frame.stored_trial_index.map(block_lookup).to_numpy()
        weights = group_weights(frame[key])
        r2, low, high = score_curves(y, prediction, weights, clusters, int(cfg.bootstrap_draws), int(cfg.seed) + target_index)
        for index in range(len(components) + 1):
            result_rows.append(dict(target=field, method='PLS' if index < len(components) else 'ridge',
                                    components=int(components[index]) if index < len(components) else -1,
                                    r2=r2[index], ci_low=low[index], ci_high=high[index],
                                    split=kind, scoring_groups=frame[key].nunique(), points=len(frame)))
        # Save deployment directions separately; all reported scores remain strictly out-of-fold.
        fraction = select_ridge(x, y, frame, row_index, kind, cfg)
        stats = statistics(x, y, weights)
        rotations, loadings = pls_directions(stats, max_components)
        ridge = ridge_coefficient(stats, fraction)
        np.savez_compressed(cache_dir / f'{field}_readout.npz',
                            unit_id=frame.unit_id.to_numpy(), stored_trial_index=frame.stored_trial_index.to_numpy(),
                            fold=folds, target=y, prediction=prediction.astype(np.float32),
                            components=components, output_names=np.asarray(output_names),
                            pls_directions=rotations / stats['x_scale'][:, None], pls_y_loadings=loadings,
                            x_mean=stats['x_mean'], y_mean=stats['y_mean'],
                            ridge_coefficient=ridge / stats['x_scale'][:, None], ridge_fraction=fraction)
        pd.DataFrame(result_rows).to_csv(output / 'variance_curves.csv', index=False)
        print(f'{field}: 1-PLS R2={r2[1]:.3f}; {max_components}-PLS R2={r2[-2]:.3f}; ridge R2={r2[-1]:.3f}', flush=True)
    results = pd.DataFrame(result_rows)
    pd.DataFrame(fold_rows).to_csv(output / 'fold_support.csv', index=False)
    plot_results(results, cfg)


def plot_results(results, cfg):
    output = Path(cfg.output)
    categories = {'region', 'cell_type'}
    for field, title, kind in TARGETS:
        fig, ax = plt.subplots(figsize=(9, 6.8))
        draw_curve(ax, results.loc[results.target.eq(field)], title, kind, field in categories, field == 'cell_type')
        ax.legend(frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, .20, 1, 1))
        note = ('D1 / D2 / Unlabeled annotation categories; unlabeled is not a biological cell type.\n'
                if field == 'cell_type' else '')
        fig.text(.08, .035, note +
                 'Separate supervised axes in the original 128D embeddings; five-fold readout validation.\n'
                 f'Equal weight per {"neuron" if kind == "neuron" else "trial"}; shaded band: 95% grouped-bootstrap interval.\n'
                 'PLS component count describes this fitting procedure, not intrinsic dimensionality.\n'
                 'Frozen encoder trained on this recording; this is not a held-out-recording evaluation.', fontsize=9)
        fig.savefig(output / f'{field}_directions.png', dpi=int(cfg.dpi), facecolor='white')
        plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    for ax, (field, title, kind) in zip(axes.flat, TARGETS):
        draw_curve(ax, results.loc[results.target.eq(field)], title, kind, field in categories, field == 'cell_type')
    axes.flat[-1].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    labels[-1] = 'Full regularized linear readout'
    axes.flat[-1].legend(handles, labels, loc='upper left', frameon=False, fontsize=12)
    axes.flat[-1].text(.02, .65,
        'Five-fold prediction of held-out data\nBands: 95% grouped-bootstrap intervals\n\n'
        'Cell label: D1, D2, Unlabeled indicators\nUnlabeled denotes annotation status.\n\n'
        'PLS counts are model components,\nnot intrinsic dimensions of a property.\n\n'
        'Readouts tested within December 10;\nencoder trained on this recording.',
        transform=axes.flat[-1].transAxes, fontsize=12, va='top', linespacing=1.5)
    fig.suptitle('Variance explained by separate supervised embedding directions', fontsize=23)
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=3, w_pad=2)
    fig.savefig(output / 'metadata_direction_overview.png', dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(f'Saved seven curves and overview in {output}', flush=True)
