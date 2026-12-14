"""Blocked readouts of fixed PCA axes; associations, not causal or forecast effects."""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.common.analysis import sha256
from src.data.recording import Recording
from src.experiments.forecasting.cue_running_geometry import window_speed
from src.experiments.forecasting.fixed_identity_task_umap import label_recording_windows


FACTORS = {
    'Animal': ('animal',), 'Session': ('session',),
    'Recording time': ('session_time_fraction',),
    'Population mean rate': ('log_rate',),
    'First 200 ms rate': ('log_early_rate',),
    'Final 200 ms rate': ('log_late_rate',),
    'Active neuron fraction': ('active_fraction',),
    'Early/late population rate': ('log_early_rate', 'log_late_rate'),
    'Licking': ('left_lick_count', 'right_lick_count'),
    'Time since cue': ('log_cue_elapsed',),
    'Choice': ('choice',), 'Outcome': ('outcome',),
    'Choice × outcome': ('condition',),
    'Running speed': ('log_speed',),
}
CATEGORICAL = {'animal', 'session', 'choice', 'outcome', 'condition'}


def annotate(cfg, frame):
    source = Path(cfg.forecast_source)
    training = OmegaConf.load(source / 'config.yaml')
    inventory = pd.read_csv(Path(cfg.source) / 'recordings.csv').set_index('recording_id')
    tables, availability = [], []
    for key, group in frame.groupby('recording_id', sort=False):
        group = group.copy()
        starts, ends = group.context_start_source_s.to_numpy(), group.context_end_source_s.to_numpy()
        np.testing.assert_allclose(ends - starts, 1., atol=1e-8, rtol=0)
        units = pd.read_csv(source / 'recordings' / key / 'units.csv')
        with Recording(Path(training.recording_root) / f'{key}.h5') as recording:
            if recording.identity != inventory.loc[key, 'source_identity']:
                raise ValueError('Recording changed since latent extraction')
            total, active, early, late = np.zeros((4, len(group)))
            for unit in units.itertuples():
                spikes = recording.spikes(int(unit.source_unit_row), starts[0], ends[-1])
                low, high = np.searchsorted(spikes, starts), np.searchsorted(spikes, ends)
                counts = high - low
                total += counts
                active += counts > 0
                early += np.searchsorted(spikes, starts + .2) - low
                late += high - np.searchsorted(spikes, ends - .2)
            rate = total / len(units)
            np.testing.assert_allclose(rate, group.population_rate_hz, atol=2e-5, rtol=2e-6)
            group['log_rate'] = np.log1p(rate)
            group['active_fraction'] = active / len(units)
            group['log_early_rate'] = np.log1p(early / (len(units) * .2))
            group['log_late_rate'] = np.log1p(late / (len(units) * .2))
            for side in ('left', 'right'):
                events = recording.events(f'{side}_lick')
                group[f'{side}_lick_count'] = np.searchsorted(events, ends) - np.searchsorted(events, starts)
            group['forecast_start_source_s'] = ends
            group, _ = label_recording_windows(group, recording)
            group = group.drop(columns='forecast_start_source_s')
            group['condition'] = group.choice + ' / ' + group.outcome
            group['log_cue_elapsed'] = np.log1p(group.seconds_since_last_cue)
            group['speed_cm_s'], group['speed_coverage'] = np.nan, 0.
            if recording.has_signal('speed', 'full'):
                times, values = recording.signal('speed', 'full')
                speed, coverage = window_speed(times, np.asarray(values).reshape(-1), starts, ends,
                                               cfg.minimum_speed_coverage)
                group['speed_cm_s'], group['speed_coverage'] = speed, coverage
            group['log_speed'] = np.log1p(group.speed_cm_s)
        group['block'] = np.floor((ends - starts[0] - .5) / cfg.block_seconds).astype(int)
        group['fold'] = group.block % cfg.folds
        availability.append(dict(recording_id=key, session=group.session.iloc[0], windows=len(group),
                                 valid_trial_windows=int(group.choice.isin(['Left', 'Right']).sum()),
                                 speed_windows=int(group.speed_cm_s.notna().sum()), neurons=len(units)))
        tables.append(group)
        print(f'Annotated {group.session.iloc[0]}: {len(group):,} windows', flush=True)
    return pd.concat(tables).sort_values('state_row').reset_index(drop=True), pd.DataFrame(availability)


def split_windows(frame, fold, purge_seconds):
    """Hold out long blocks, purge adjacent contexts, and keep cue intervals apart."""
    test = frame.fold.to_numpy() == fold
    train = ~test
    for _, group in frame.groupby('recording_id', sort=False):
        idx = group.index.to_numpy()
        held = idx[test[idx]]
        if not len(held):
            continue
        times = frame.loc[idx, 'context_end_source_s'].to_numpy()
        held_times = np.sort(frame.loc[held, 'context_end_source_s'].to_numpy())
        insertion = np.searchsorted(held_times, times)
        left = held_times[np.maximum(insertion - 1, 0)]
        right = held_times[np.minimum(insertion, len(held_times) - 1)]
        gap = np.minimum(abs(times - left), abs(times - right))
        train[idx[gap < purge_seconds + 1 - 1e-7]] = False
        held_cues = frame.loc[held, 'last_cue_trial_index']
        held_cues = held_cues[held_cues >= 0]
        train[idx[group.last_cue_trial_index.isin(held_cues)]] = False
    if not train.any() or not test.any() or (train & test).any():
        raise ValueError('Empty or overlapping validation split')
    return np.flatnonzero(train), np.flatnonzero(test)


def factor_design(frame, train, cfg, names):
    """Fit numerical bases only on training rows; retain missingness explicitly."""
    designs = {}
    for factor in names:
        blocks = []
        for column in FACTORS[factor]:
            if column in CATEGORICAL:
                encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
                encoder.fit(frame.iloc[train][[column]].astype(str))
                block = encoder.transform(frame[[column]].astype(str))
            else:
                values = frame[column].to_numpy(float)
                missing = ~np.isfinite(values)
                finite_train = values[train][~missing[train]]
                if not len(finite_train):
                    raise ValueError(f'No training values for {column}')
                values = np.where(missing, np.median(finite_train), values)[:, None]
                if np.ptp(finite_train) < 1e-10:
                    block = np.zeros((len(frame), 1))
                else:
                    basis = SplineTransformer(n_knots=cfg.spline_knots, degree=3, knots='uniform',
                                              include_bias=False, extrapolation='constant')
                    basis.fit(values[train])
                    block = basis.transform(values)
                block = np.column_stack([block, missing.astype(float)])
            blocks.append(block)
        designs[factor] = np.column_stack(blocks)
    # Session-specific smooth drift is useful even if sessions drift in opposite directions.
    if 'Recording time' in designs and 'Session' in designs:
        designs['Recording time'] = np.einsum('ni,nj->nij', designs['Session'],
                                             designs['Recording time']).reshape(len(frame), -1)
    return designs


def evaluate(frame, targets, models, cfg, cohort, contrasts=()):
    frame = frame.reset_index(drop=True)
    names = list(dict.fromkeys(name for factors in models.values() for name in factors))
    predictions = {name: np.full_like(targets, np.nan) for name in models}
    train_mean = np.full_like(targets, np.nan)
    splits = []
    for fold in range(cfg.folds):
        train, test = split_windows(frame, fold, cfg.purge_seconds)
        designs = factor_design(frame, train, cfg, names)
        train_mean[test] = targets[train].mean(axis=0)
        splits.append(dict(cohort=cohort, fold=fold, train_windows=len(train), test_windows=len(test)))
        for name, factors in models.items():
            design = np.column_stack([designs[factor] for factor in factors])
            scale = StandardScaler().fit(design[train])
            design = scale.transform(design)
            model = Ridge(alpha=cfg.ridge_alpha).fit(design[train], targets[train])
            predictions[name][test] = model.predict(design[test])
    scores, session_scores, deltas = [], [], []
    for name, prediction in predictions.items():
        if not np.isfinite(prediction).all():
            raise ValueError('Incomplete held-out predictions')
        r2 = r2_score(targets, prediction, multioutput='raw_values')
        denominator = np.sum((targets - train_mean)**2, axis=0)
        relative = 1 - np.sum((targets - prediction)**2, axis=0) / denominator
        for pc, (value, versus_train) in enumerate(zip(r2, relative), 1):
            scores.append(dict(cohort=cohort, model=name, pc=pc, r2=value,
                               r2_vs_training_mean=versus_train, windows=len(frame)))
        for session, group in frame.groupby('session'):
            r2_session = r2_score(targets[group.index], prediction[group.index], multioutput='raw_values')
            for pc, value in enumerate(r2_session, 1):
                session_scores.append(dict(cohort=cohort, model=name, session=session, pc=pc,
                                           r2=value, windows=len(group)))
    for label, added, baseline in contrasts:
        baseline_error = np.sum((targets - predictions[baseline])**2, axis=0)
        new_error = np.sum((targets - predictions[added])**2, axis=0)
        total = np.sum((targets - targets.mean(axis=0))**2, axis=0)
        for pc in range(targets.shape[1]):
            deltas.append(dict(cohort=cohort, factor=label, baseline=baseline, model=added, pc=pc + 1,
                               delta_r2=(baseline_error[pc] - new_error[pc]) / total[pc],
                               fraction_residual_error_removed=1 - new_error[pc] / baseline_error[pc]))
    print(f'Completed {cohort}: {len(frame):,} windows, {len(models)} models', flush=True)
    return pd.DataFrame(scores), pd.DataFrame(session_scores), pd.DataFrame(deltas), pd.DataFrame(splits), predictions


def plot(output, frame, pcs, variance, scores, deltas):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    core = scores[scores.cohort.eq('All five sessions')]
    order = ['Animal', 'Session', 'Session + recording time', 'Population mean rate',
             'First 200 ms rate', 'Final 200 ms rate',
             'Active neuron fraction', 'Early/late population rate', 'Licking', 'Time since cue',
             'Session + time + rate', 'Combined factors']
    matrix = core.pivot(index='model', columns='pc', values='r2').loc[order].to_numpy()
    adjusted = deltas[(deltas.cohort.eq('All five sessions')) &
                      deltas.baseline.eq('Session + time + rate')].pivot(index='factor', columns='pc', values='delta_r2')
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1.2, 1]}, layout='constrained')
    for ax, values, labels, title, maximum in [
        (axes[0], matrix, order, 'Held-out R²: how well each factor set predicts a PC', 1.),
        (axes[1], adjusted.to_numpy(), adjusted.index, 'Added R² beyond session, recording time, and mean rate',
         max(.05, float(adjusted.to_numpy().max()))),
    ]:
        norm = TwoSlopeNorm(vmin=min(-.05, float(values.min())), vcenter=0, vmax=maximum)
        artist = ax.imshow(values, cmap='RdBu', norm=norm, aspect='auto')
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xticks(range(len(variance)), [f'PC{i+1}\n{v:.1%}' for i, v in enumerate(variance)])
        ax.set_title(title, fontsize=11, pad=15)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(j, i, f'{values[i,j]:.2f}', ha='center', va='center', fontsize=9,
                        color='white' if norm(values[i,j]) > .82 or norm(values[i,j]) < .15 else 'black')
        bar = fig.colorbar(artist, ax=ax, orientation='horizontal', pad=.09, shrink=.85)
        bar.set_ticks(np.linspace(0, maximum, 5))
    fig.suptitle('What predicts the leading population-state PCs?\n20,933 one-second windows · five sessions · April 8 excluded', fontsize=16)
    fig.savefig(output / 'pc_predictor_scores.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    for j, ax in enumerate(axes.flat):
        for session, group in frame.groupby('session'):
            ax.scatter(np.expm1(group.log_late_rate), pcs[group.index, j], s=2, alpha=.28,
                       label=session[:10], linewidths=0)
        ax.set(xlabel='Final 200 ms population rate (Hz/neuron)', ylabel=f'PC{j+1}',
               title=f'PC{j+1}: {variance[j]:.1%} variance')
    axes.flat[0].legend(markerscale=4, fontsize=8)
    fig.suptitle('PC scores versus recent population firing rate · colors identify sessions', fontsize=15)
    fig.savefig(output / 'pcs_vs_firing_rate.png', dpi=180)
    plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    if cfg.components != 6 or cfg.folds < 2 or cfg.purge_seconds < 0:
        raise ValueError('This six-PC analysis needs at least two folds and a nonnegative purge')
    output.mkdir(parents=True, exist_ok=False)
    frame = pd.read_csv(source / 'coordinates.csv')
    states = np.load(source / 'cache/dynamic_states.npz')['states'].astype(float)
    np.testing.assert_array_equal(frame.state_row, np.arange(len(states)))
    pca = PCA().fit(states)
    pcs = pca.transform(states)[:, :cfg.components]
    variance = pca.explained_variance_ratio_[:cfg.components]
    frame, availability = annotate(cfg, frame)
    for j in range(cfg.components):
        frame[f'pc_{j+1}'] = pcs[:, j]
    frame.to_csv(output / 'window_factors.csv', index=False)
    availability.to_csv(output / 'factor_availability.csv', index=False)
    pd.DataFrame(dict(pc=np.arange(1, 33), variance_fraction=pca.explained_variance_ratio_,
                      cumulative_fraction=pca.explained_variance_ratio_.cumsum())).to_csv(output / 'pca_variance.csv', index=False)
    main = ['Animal', 'Session', 'Population mean rate', 'First 200 ms rate', 'Final 200 ms rate', 'Active neuron fraction',
            'Early/late population rate', 'Licking', 'Time since cue']
    models = {name: [name] for name in main}
    drift = ['Session', 'Recording time']
    controls = drift + ['Population mean rate']
    models['Session + recording time'] = drift
    models['Session + time + rate'] = controls
    extras = ['Active neuron fraction', 'Early/late population rate', 'Licking', 'Time since cue']
    contrasts = []
    for extra in extras:
        models[f'Controls + {extra}'] = controls + [extra]
        contrasts.append((extra, f'Controls + {extra}', 'Session + time + rate'))
    models['Combined factors'] = controls + extras
    neural_controls = controls + ['Active neuron fraction', 'Early/late population rate']
    models['Neural + drift controls'] = neural_controls
    for extra in ['Licking', 'Time since cue']:
        models[f'Neural controls + {extra}'] = neural_controls + [extra]
        contrasts.append((extra, f'Neural controls + {extra}', 'Neural + drift controls'))
    results = [evaluate(frame, pcs, models, cfg, 'All five sessions', contrasts)]
    trial_mask = frame.choice.isin(['Left', 'Right']) & frame.outcome.isin(['Rewarded', 'Omission'])
    trial_controls = controls + ['Time since cue', 'Licking', 'Active neuron fraction', 'Early/late population rate']
    task_models = {'Task controls': trial_controls}
    task_contrasts = []
    for factor in ('Choice', 'Outcome', 'Choice × outcome'):
        task_models[factor] = [factor]
        task_models[f'Controls + {factor}'] = trial_controls + [factor]
        task_contrasts.append((factor, f'Controls + {factor}', 'Task controls'))
    results.append(evaluate(frame.loc[trial_mask], pcs[trial_mask], task_models, cfg, 'Valid trial windows', task_contrasts))
    speed_mask = frame.speed_cm_s.notna()
    if speed_mask.any():
        speed_models = {'Running speed': ['Running speed'], 'Controls': controls,
                        'Controls + running': controls + ['Running speed'],
                        'Neural + task controls': trial_controls,
                        'Neural + task + running': trial_controls + ['Running speed']}
        speed_contrasts = [('Running speed', 'Controls + running', 'Controls'),
                           ('Running speed', 'Neural + task + running', 'Neural + task controls')]
        results.append(evaluate(frame.loc[speed_mask], pcs[speed_mask], speed_models, cfg,
                                'Running-covered windows', speed_contrasts))
    scores, session_scores, deltas, splits = [pd.concat([result[i] for result in results], ignore_index=True)
                                             for i in range(4)]
    for name, table in [('scores', scores), ('per_session_scores', session_scores),
                        ('incremental_scores', deltas), ('split_sizes', splits)]:
        table.to_csv(output / f'{name}.csv', index=False)
    associations = []
    for factor in ['population_rate_hz', 'active_fraction', 'session_time_fraction',
                   'seconds_since_last_cue', 'left_lick_count', 'right_lick_count']:
        valid = frame[factor].notna()
        for j in range(cfg.components):
            associations.append(dict(factor=factor, pc=j+1,
                                     pearson=pearsonr(frame.loc[valid, factor], pcs[valid, j]).statistic,
                                     spearman=spearmanr(frame.loc[valid, factor], pcs[valid, j]).statistic))
    pd.DataFrame(associations).to_csv(output / 'descriptive_correlations.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_sha256=sha256(source / 'cache/dynamic_states.npz'),
                    target='Six leading fixed PCA axes fitted descriptively on all cached states; no whitening.',
                    validation='Five folds of 60-second blocks, alternating within sessions; 20-second separation between train/test contexts; cue intervals never split across train/test.',
                    model='Additive cubic splines with training-only uniform knots and standardization; ridge alpha=10. Session-specific time splines. Shared curves for other continuous factors.',
                    scope='Same-session association readouts, not unseen-session transfer or causal forecasting; neural factors use the same spikes as the target states. PCA and latent model are fixed, not refitted per fold.',
                    task='Choice/outcome are retrospective labels at context end, analyzed only on usable trial windows; category mean effects, no explicit condition-by-time interactions.',
                    unavailable='Running speed available only on December 10. Video/pupil features not included: their clock alignment was not independently validated.',
                    comparisons='R² uses pooled out-of-fold errors. Incremental R² is the matched-row added-versus-control difference; correlated factor scores are not additive.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    plot(output, frame, pcs, variance, scores, deltas)
    page = ['<!doctype html><meta charset="utf-8"><title>Population PC predictors</title>',
            '<style>body{font:16px/1.5 system-ui;max-width:1500px;margin:30px auto;padding:20px}img{max-width:100%}td,th{padding:6px}</style>',
            '<h1>Factors predicting population-state PCs</h1>',
            '<p>Same five sessions and consecutive one-second windows as the UMAP; April 8 excluded. Six PCs capture 99.15% of variance.</p>',
            '<p>Readout validation holds out 60-second time blocks with 20-second gaps and excludes shared cue intervals. These are descriptive same-session associations. The latent model and PCA basis are fixed; firing-rate factors summarize the same spikes used by the encoder.</p>',
            '<img src="pc_predictor_scores.png"><img src="pcs_vs_firing_rate.png">',
            '<h2>Coverage</h2>', availability.to_html(index=False),
            '<h2>Readout scores</h2>', scores.round(4).to_html(index=False),
            '<h2>Incremental R²</h2>', deltas.round(4).to_html(index=False),
            '<p>Combined factors means session, recording time, full-window and early/late population rate, active-neuron fraction, licking, and time since cue. Task-label scores describe average choice/outcome effects, not every possible condition-specific temporal code. Running is measured only on December 10. Video/pupil factors were not tested because clock alignment needs separate validation.</p>',
            '<p>Negative R² means worse than the evaluation-set mean. Added R² measures improvement on the same rows, not unique causal variance. Correlated factors may explain overlapping variance.</p>',
            '<p>' + ' · '.join(f'<a href="{escape(name)}">{escape(name)}</a>' for name in
                              ['scores.csv', 'incremental_scores.csv', 'per_session_scores.csv', 'window_factors.csv', 'config.yaml']) + '</p>']
    (output / 'index.html').write_text('\n'.join(page))
    print(scores[scores.cohort.eq('All five sessions')].pivot(index='model', columns='pc', values='r2').round(3).to_string(), flush=True)
    print('Completed:', output, flush=True)
