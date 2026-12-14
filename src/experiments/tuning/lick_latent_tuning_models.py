"""Regularized encoding comparisons for minute-scale lick tuning."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

MODELS = ['time', 'controls', 'latents', 'combined']
COLORS = ['#8b929b', '#db8d35', '#419795', '#7150a3']


def predict_models(control, latent, target, train, test, cfg, combined_only=False):
    pca = PCA(n_components=min(cfg.latent_components, len(train) - 1, latent.shape[1]), svd_solver='full')
    latent_train = pca.fit_transform(latent[train])
    latent_test = pca.transform(latent[test])
    inputs = {
        'time': (control[train, :3], control[test, :3]),
        'controls': (control[train], control[test]),
        'latents': (latent_train, latent_test),
        'combined': (np.column_stack([control[train], latent_train]),
                     np.column_stack([control[test], latent_test]))}
    predictions = {}
    for name in (['combined'] if combined_only else MODELS):
        x_train, x_test = inputs[name]
        scaler = StandardScaler().fit(x_train)
        model = Ridge(alpha=cfg.ridge_alpha).fit(scaler.transform(x_train), target[train])
        predictions[name] = model.predict(scaler.transform(x_test))
    return predictions


def r_squared(actual, predicted):
    keep = np.isfinite(actual) & np.isfinite(predicted)
    if keep.sum() < 3 or np.var(actual[keep]) < 1e-10:
        return np.nan
    return 1 - np.sum((actual[keep] - predicted[keep]) ** 2) / np.sum((actual[keep] - actual[keep].mean()) ** 2)


def analyze(cfg, units, windows, latents, rates, magnitude, lag):
    time = windows.center_min.to_numpy()
    time = (time - time.mean()) / time.std()
    behavior_columns = ['left_lick_hz', 'right_lick_hz', 'bout_hz', 'reward_hz',
                        'trial_fraction', 'mean_abs_speed', 'population_rate_hz']
    behavior = np.log1p(windows[behavior_columns].to_numpy())
    controls = np.column_stack([time, time ** 2, time ** 3, behavior])
    common_valid = np.isfinite(controls).all(1) & np.isfinite(latents).all(1)
    folds = np.array_split(np.arange(len(windows)), cfg.folds)
    shift_values = np.arange(5, len(windows) - 4)
    rng = np.random.default_rng(cfg.seed)
    shifts = rng.choice(shift_values, min(cfg.shift_controls, len(shift_values)), replace=False)
    metrics, predictions, null_rows = [], [], []
    for target_name, values in [('magnitude', magnitude), ('lag', lag)]:
        analyzed = 0
        for unit in np.flatnonzero(units.selected):
            target = values[:, unit]
            valid = np.flatnonzero(common_valid & np.isfinite(target))
            if len(valid) < cfg.minimum_windows or np.std(target[valid]) < 1e-5:
                continue
            unit_control = np.column_stack([controls, np.log1p(rates[:, unit])])
            fit = predict_models(unit_control, latents, target, valid, valid, cfg)
            blocked = {name: np.full(len(windows), np.nan) for name in MODELS}
            for fold in folds:
                test = np.intersect1d(fold, valid)
                train = valid[(valid < fold[0] - cfg.purge_windows) | (valid > fold[-1] + cfg.purge_windows)]
                if len(test) == 0 or len(train) < 12:
                    continue
                estimates = predict_models(unit_control, latents, target, train, test, cfg)
                for name in MODELS:
                    blocked[name][test] = estimates[name]
            unit_id = int(units.id.iloc[unit])
            base_fit = r_squared(target[valid], fit['controls'])
            for name in MODELS:
                metrics.append(dict(unit_index=int(unit), unit_id=unit_id, target=target_name,
                                    model=name, n_windows=len(valid), sorting=units.decoder_label.iloc[unit],
                                    region=units.ccf_acronym.iloc[unit],
                                    fit_r2=r_squared(target[valid], fit[name]),
                                    blocked_r2=r_squared(target, blocked[name]),
                                    blocked_windows=int(np.isfinite(blocked[name]).sum()),
                                    blocked_mae=float(np.nanmean(abs(target - blocked[name])))))
                for i, w in enumerate(valid):
                    predictions.append(dict(unit_index=int(unit), unit_id=unit_id, target=target_name,
                                            model=name, window=int(w), center_min=windows.center_min.iloc[w],
                                            observed=target[w], fit=fit[name][i], blocked=blocked[name][w]))
            for shift in shifts:
                estimate = predict_models(unit_control, np.roll(latents, shift, axis=0), target,
                                          valid, valid, cfg, combined_only=True)['combined']
                null_rows.append(dict(unit_id=unit_id, target=target_name, shift_minutes=int(shift * cfg.window_s / 60),
                                      fit_delta_r2=r_squared(target[valid], estimate) - base_fit))
            analyzed += 1
            if analyzed % 25 == 0:
                print(f'{target_name}: fitted {analyzed} units', flush=True)
        print(f'{target_name}: finished {analyzed} units', flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(predictions), pd.DataFrame(null_rows)


def plot(cfg, units, windows, metrics, predictions, shifts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    output = Path(cfg.output)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.7))
    summary = []
    rng = np.random.default_rng(cfg.seed)
    for row, target in enumerate(['magnitude', 'lag']):
        frame = metrics.loc[metrics.target.eq(target)]
        n = frame.unit_id.nunique()
        ylabel = 'Correlation magnitude |r|' if target == 'magnitude' else 'Peak lag (seconds)'
        for column, score in enumerate(['fit_r2', 'blocked_r2']):
            ax = axes[row, column]
            for i, (name, color) in enumerate(zip(MODELS, COLORS)):
                values = frame.loc[frame.model.eq(name), score].dropna().to_numpy()
                ax.scatter(i + rng.uniform(-.12, .12, len(values)), values, s=12, color=color, alpha=.45)
                if len(values):
                    ax.plot([i - .23, i + .23], [np.median(values)] * 2, color='black', lw=2)
                summary.append(dict(target=target, model=name, evaluation=score, units=len(values),
                                    median_r2=np.median(values) if len(values) else np.nan,
                                    positive_units=int(np.sum(values > 0))))
            ax.axhline(0, color='#888888', lw=.8)
            ax.set_xticks(range(4), ['Time', 'Controls', 'Latents', 'Combined'])
            ax.set_ylabel(f'{ylabel}\nR² across minutes')
            ax.set_title(('Descriptive fit' if column == 0 else 'Held-out time blocks') + f' · {n} units')
            if column == 1:
                # Symmetric log preserves negative failures without hiding positive results.
                ax.set_yscale('symlog', linthresh=.5)
                ax.set_yticks([-100, -10, -1, 0, .5, 1])
                ax.set_yticklabels(['−100', '−10', '−1', '0', '0.5', '1'])
        table = frame.pivot(index='unit_id', columns='model', values='fit_r2')
        delta = table.combined - table.controls
        null = shifts.loc[shifts.target.eq(target)].groupby('unit_id').fit_delta_r2.median().reindex(delta.index)
        ax = axes[row, 2]
        ax.scatter(null, delta, s=22, color=COLORS[3], alpha=.6)
        low = min(0, delta.min(), null.min())
        high = max(delta.max(), null.max()) + .015
        ax.plot([low, high], [low, high], '--', color='#777777')
        ax.set(xlim=(low, high), ylim=(low, high), xlabel='Median gain with time-shifted latents',
               ylabel='Gain with correctly aligned latents', title='Added fit R² beyond controls')
    fig.suptitle('December 10 · Does dynamic population state explain changing lick tuning?', fontsize=16)
    fig.text(.07, .02, 'Nonoverlapping 1-min windows; 5 latent PCs; fixed ridge penalty. Controls: time, licking, bouts, reward, speed, trial occupancy, population and unit rates.\n'
             'Each dot is a unit; black bars are medians. Descriptive selection and encoder use this recording. Shift comparison is not a significance test.', fontsize=9)
    fig.tight_layout(rect=(0, .075, 1, .95))
    fig.savefig(output / 'latent_tuning_summary.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(summary).to_csv(output / 'summary.csv', index=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    example_rows = []
    for row, target in enumerate(['magnitude', 'lag']):
        frame = metrics.loc[metrics.target.eq(target)]
        table = frame.pivot(index='unit_id', columns='model', values='fit_r2')
        gain = table.combined - table.controls
        null = shifts.loc[shifts.target.eq(target)].groupby('unit_id').fit_delta_r2.median()
        example_ids = (gain - null).sort_values(ascending=False).index[:3]
        for column, unit_id in enumerate(example_ids):
            ax = axes[row, column]
            part = predictions.loc[predictions.target.eq(target) & predictions.unit_id.eq(unit_id)]
            observed = part.loc[part.model.eq('combined')].set_index('window')
            ax.scatter(observed.center_min, observed.observed, color='#242e38', s=19, label='Observed', zorder=5)
            for name, color in [('controls', COLORS[1]), ('combined', COLORS[3])]:
                p = part.loc[part.model.eq(name)].set_index('window').reindex(windows.window)
                ax.plot(windows.center_min, p['fit'], color=color, lw=1.5, label=name.capitalize())
            unit = units.loc[units.id.eq(unit_id)].iloc[0]
            ax.set(title=f'Unit {unit_id} · {unit.ccf_acronym} {unit.decoder_label.upper()}\n'
                         f'Added R² {gain.loc[unit_id]:.2f}; shifted median {null.loc[unit_id]:.2f}',
                   xlabel='Recording time (min)', ylabel='Peak |r|' if target == 'magnitude' else 'Peak lag (s)')
            if target == 'lag':
                ax.axhline(0, color='#aaaaaa', lw=.7)
                ax.set_ylim(-1.05, 1.05)
            if row == 0 and column == 0:
                ax.legend(fontsize=8, frameon=False)
            example_rows.append(dict(target=target, unit_id=unit_id, fit_delta_r2=gain.loc[unit_id],
                                     shifted_median_delta_r2=null.loc[unit_id]))
    fig.suptitle('Exploratory examples · largest added fit relative to shifted-latent controls', fontsize=15)
    fig.text(.07, .015, 'Lines are full-data fits, not held-out predictions. Lag dots require |r| ≥ 0.15 and an interior peak. Positive lag: neural activity follows licking.', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(output / 'latent_tuning_examples.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(example_rows).to_csv(output / 'examples.csv', index=False)
