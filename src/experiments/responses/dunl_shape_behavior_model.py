"""Multivariate curve regression, local residual permutations, and blocked validation."""
import numpy as np

from src.experiments.responses.dunl_direction_behavior import orthogonal_basis


GROUPS = {
    'Response': ['no_response'],
    'Choice': ['side'],
    'Outcome': ['outcome'],
    'Latency': ['latency'],
    'Licking': ['log_licks_0_1', 'log_licks_1_3', 'log_licks_3_5', 'lick_centroid_s'],
}
CONTEXT = ['log_spikes', 'probability']
TIME = ['session_time', 'session_time_squared', 'session_time_cubed']
FEATURES = CONTEXT + TIME + sum(GROUPS.values(), [])


def design(table):
    table = table.copy()
    responded = table.condition.isin(['Reward', 'Omission'])
    t = table.goCue_start_time.to_numpy(float)
    t = 2*(t-t.min())/max(np.ptp(t), 1)-1
    table['session_time'] = t
    table['session_time_squared'] = t*t
    table['session_time_cubed'] = t*t*t
    table['log_spikes'] = np.log1p(table.spike_count)
    table['side'] = np.where(responded, table.right_choice-.5, 0)
    table['outcome'] = np.where(responded, table.reward-.5, 0)
    for name, source in [('latency', 'log_reaction_time'), ('probability', 'chosen_probability')]:
        table[name] = np.where(responded, table[source]-table.loc[responded, source].mean(), 0)
    return table[FEATURES].to_numpy(float)


def local_permutations(trials, random_keys, block_size):
    """The same trial random keys are reused across simultaneous neurons."""
    result = np.tile(np.arange(len(trials)), (random_keys.shape[1]+1, 1))
    for block in np.unique(trials//block_size):
        take = np.flatnonzero(trials//block_size == block)
        order = np.argsort(random_keys[trials[take]], axis=0).T
        result[1:, take] = take[order]
    return result


def partial_curve_test(y, x, columns, permutations):
    """Freedman–Lane test of extra full-curve sum of squares, conditional on other predictors."""
    other = [i for i in range(x.shape[1]) if i not in columns]
    reduced = orthogonal_basis(np.column_stack([np.ones(len(y)), x[:, other]]))
    residual_y = y-reduced@(reduced.T@y)
    residual_x = x[:, columns]-reduced@(reduced.T@x[:, columns])
    added = orthogonal_basis(residual_x)
    if added.shape[1] == 0 or len(y)-reduced.shape[1]-added.shape[1] < 8:
        return np.nan, np.nan
    observed = np.sum((added.T@residual_y)**2)
    total = np.sum(residual_y**2)
    exceed = 0
    # Reindex the projection basis rather than materializing permutation x trial x time.
    for start in range(1, len(permutations), 250):
        inverse = np.argsort(permutations[start:start+250], axis=1)
        weights = added[inverse].transpose(0, 2, 1)
        projected = weights.reshape(-1, len(y))@residual_y
        statistic = (projected.reshape(len(inverse), added.shape[1], -1)**2).sum(axis=(1, 2))
        exceed += int(np.sum(statistic >= observed-1e-12))
    return float(observed/max(total, 1e-12)), (1+exceed)/len(permutations)


def ridge_prediction(x, y, train, test, alpha):
    mean, scale = x[train].mean(axis=0), x[train].std(axis=0)
    z = (x-mean)/np.maximum(scale, 1e-8)
    ym = y[train].mean(axis=0)
    beta = np.linalg.solve(z[train].T@z[train]+alpha*np.eye(x.shape[1]),
                           z[train].T@(y[train]-ym))
    return ym+z[test]@beta


def choose_alpha(x, y, inner_splits, alphas):
    errors = np.zeros(len(alphas))
    for train, test in inner_splits:
        mean, scale = x[train].mean(axis=0), x[train].std(axis=0)
        z = (x-mean)/np.maximum(scale, 1e-8)
        ym = y[train].mean(axis=0)
        u, singular, vt = np.linalg.svd(z[train], full_matrices=False)
        weights = singular[None]/(singular[None]**2+np.asarray(alphas)[:, None])
        predictions = ym+np.einsum('nk,ak,kt->ant', z[test]@vt.T, weights,
                                   u.T@(y[train]-ym), optimize=True)
        errors += ((y[test][None]-predictions)**2).sum(axis=(1, 2))
    return alphas[np.argmin(errors)]


def cross_validate(y, x, trials, fold_keys, cfg):
    all_columns = list(range(x.shape[1]))
    options = {'Context': list(range(len(CONTEXT))),
               'Time': list(range(len(CONTEXT)+len(TIME))), 'Full': all_columns}
    for group, names in GROUPS.items():
        options['Without '+group] = [i for i in all_columns if FEATURES[i] not in names]
    blocks = trials//cfg.cv_block_trials
    unique = np.unique(blocks)
    if len(unique) < cfg.cv_folds:
        return {}
    errors = {key: 0. for key in options}
    selected_alphas = {key: [] for key in options}
    alphas = list(cfg.get('ridge_alphas', [cfg.get('ridge_alpha', 3.)]))
    total, coverage = 0., np.zeros(len(y), int)
    for repeat in range(cfg.cv_repeats):
        order = unique[np.argsort(fold_keys[unique, repeat])]
        mapping = dict(zip(order, np.arange(len(order)) % cfg.cv_folds))
        folds = np.array([mapping[b] for b in blocks])
        for fold in range(cfg.cv_folds):
            test = folds == fold
            train = ~test & (np.min(abs(trials[:, None]-trials[test][None]), axis=1) > 1)
            if train.sum() < 15:
                return {}
            coverage[test] += 1
            total += np.sum((y[test]-y[train].mean(axis=0))**2)
            inner_splits = []
            if len(alphas) > 1:
                inner_unique = np.unique(blocks[train])
                inner_order = inner_unique[np.argsort(fold_keys[inner_unique, (repeat+1) % cfg.cv_repeats])]
                assignment = dict(zip(inner_order, np.arange(len(inner_order)) % cfg.inner_folds))
                inner_ids = np.array([assignment.get(b, -1) for b in blocks])
                for inner in range(cfg.inner_folds):
                    inner_test = train & (inner_ids == inner)
                    inner_train = train & ~inner_test & (np.min(abs(trials[:, None]-trials[inner_test][None]), axis=1) > 1)
                    if inner_train.sum() < 8:
                        return {}
                    inner_splits.append((inner_train, inner_test))
            for name, columns in options.items():
                alpha = choose_alpha(x[:, columns], y, inner_splits, alphas) if len(alphas) > 1 else alphas[0]
                selected_alphas[name].append(alpha)
                predicted = ridge_prediction(x[:, columns], y, train, test, alpha)
                errors[name] += np.sum((y[test]-predicted)**2)
    np.testing.assert_array_equal(coverage, cfg.cv_repeats)
    result = {'cv_full_r2': 1-errors['Full']/total,
              'cv_time_r2': 1-errors['Time']/total,
              'cv_context_r2': 1-errors['Context']/total,
              'cv_time_gain': (errors['Context']-errors['Time'])/total,
              'cv_behavior_gain': (errors['Time']-errors['Full'])/total}
    result.update({f'cv_unique_{group}': (errors['Without '+group]-errors['Full'])/total for group in GROUPS})
    result['median_full_alpha'] = float(np.median(selected_alphas['Full']))
    return result
