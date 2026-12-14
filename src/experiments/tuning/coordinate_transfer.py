"""Source-only coordinate readouts, transferred with a frozen shared NuCLR encoder."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.model_selection import KFold

from src.common.checkpoints import checkpoint_identity, load_model
from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import selected_units
from src.experiments.tuning.metadata_directions import group_weights, statistics, pls_directions, ridge_coefficient
from src.experiments.tuning.nuclr_multisession_umap import extract_session

AXES = ('ml', 'ap', 'dv')
COORDINATES = [f'ccf_{axis}' for axis in AXES]
METHODS = ('PLS5', 'ridge', 'rate_only', 'source_mean')
COLORS = dict(PLS5='#0072b2', ridge='#d55e00', rate_only='#009e73', source_mean='#777777')


def inventory(cfg):
    pretrained = {'/'.join(key) for key in json.loads(
        (Path(cfg.training_run) / 'cohort.json').read_text())['recording_keys']}
    rows, sessions = [], []
    for path in sorted(Path(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, units = selected_units(recording, cfg.regions, cfg.sorting)
            coordinates = units.reindex(columns=COORDINATES).to_numpy(float)
            valid = np.isfinite(coordinates).all(1) & (coordinates > 0).all(1)
            key = '/'.join(str(recording.info[field]) for field in ('animal', 'session', 'recording'))
            date = str(recording.info['session'])[:10]
            name = key.replace('/', '_')
            eligible = int(valid.sum()) >= int(cfg.folds)
            rows.append(dict(recording=key, animal=str(recording.info['animal']), date=date,
                             context_neurons=len(units), annotated_neurons=int(valid.sum()),
                             encoder_pretraining=key in pretrained, eligible=eligible,
                             exclusion='' if eligible else 'No sufficient CP/ACB units with finite positive CCF coordinates'))
            if eligible:
                session = dict(name=name, label=date, recording=key, animal=str(recording.info['animal']))
                existing = cfg.existing_cache_names.get(date)
                if existing:
                    session['existing_source'] = str(Path(cfg.existing_cache_root) / existing)
                sessions.append(OmegaConf.create(session))
    pd.DataFrame(rows).to_csv(Path(cfg.output) / 'recording_inventory.csv', index=False)
    sources = [session for session in sessions if session.recording == cfg.source_recording]
    if len(sources) != 1:
        raise ValueError('Expected exactly one eligible source recording')
    return sources[0], [session for session in sessions if session.recording != cfg.source_recording]


def extract(cfg, session, model, training):
    extraction = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    extraction.output = str(Path(cfg.output) / 'cache' / 'recordings')
    frame, x, support = extract_session(extraction, session, model, training)
    units = pd.read_csv(Path(extraction.output) / session.name / 'units.csv')
    lookup = units.set_index('global_unit_id')
    for column in COORDINATES + ['device_name']:
        frame[column] = frame.global_unit_id.map(lookup[column])
    valid = np.isfinite(frame[COORDINATES]).all(axis=1) & frame[COORDINATES].gt(0).all(axis=1)
    support['missing_ccf_points'] = int((~valid).sum())
    frame, x = frame.loc[valid].reset_index(drop=True), x[valid].astype(np.float64)
    support['scored_neurons'] = frame.unit_id.nunique()
    support['scored_points'] = len(frame)
    if frame.empty or not frame.total_spikes.gt(0).all():
        raise ValueError('Expected nonempty, active windows with CCF annotations')
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=2e-7)
    return frame, x, support


def neuron_splits(frame, folds, seed):
    units = np.sort(frame.unit_id.unique())
    for training, testing in KFold(folds, shuffle=True, random_state=seed).split(units):
        train = np.flatnonzero(frame.unit_id.isin(units[training]))
        test = np.flatnonzero(frame.unit_id.isin(units[testing]))
        assert not set(frame.unit_id.iloc[train]) & set(frame.unit_id.iloc[test])
        yield train, test


def neuron_average(values, unit_ids):
    """Average trial predictions without renormalizing the resulting vector."""
    _, inverse, counts = np.unique(unit_ids, return_inverse=True, return_counts=True)
    total = np.zeros((len(counts), values.shape[1]))
    np.add.at(total, inverse, values)
    return total / counts[:, None]


def select_fractions(frame, x, cfg):
    """Tune ridge only on source neurons, using the final neuron-level scoring unit."""
    errors = np.zeros((len(cfg.ridge_fractions), len(AXES)))
    y = frame[COORDINATES].to_numpy(float)
    for train, test in neuron_splits(frame, int(cfg.inner_folds), int(cfg.seed) + 1):
        stats = statistics(x[train], y[train], group_weights(frame.unit_id.iloc[train]))
        test_x = (x[test] - stats['x_mean']) / stats['x_scale']
        ids = frame.unit_id.iloc[test].to_numpy()
        truth = neuron_average(y[test], ids)
        for index, fraction in enumerate(cfg.ridge_fractions):
            pred = test_x @ ridge_coefficient(stats, fraction) + stats['y_mean']
            errors[index] += ((neuron_average(pred, ids) - truth) ** 2).sum(0)
    return np.asarray(cfg.ridge_fractions)[errors.argmin(0)]


def fit_readouts(frame, x, cfg):
    weights = group_weights(frame.unit_id)
    y = frame[COORDINATES].to_numpy(float)
    fractions = select_fractions(frame, x, cfg)
    stats = statistics(x, y, weights)
    coefficients, rotations, loadings, ridge = [], [], [], []
    for column, fraction in enumerate(fractions):
        separate = dict(stats, cross=stats['cross'][:, column:column + 1])
        r, q = pls_directions(separate, int(cfg.components))
        coefficients.append((r @ q.T).ravel() / stats['x_scale'])
        rotations.append(r / stats['x_scale'][:, None])
        loadings.append(q.ravel())
        ridge.append(ridge_coefficient(separate, fraction).ravel() / stats['x_scale'])
    rate = frame.window_rate_hz.to_numpy(float)
    w = weights / weights.sum()
    rate_mean = w @ rate
    rate_variance = w @ ((rate - rate_mean) ** 2)
    rate_coefficient = ((w * (rate - rate_mean)) @ (y - stats['y_mean']) / rate_variance
                        if rate_variance > 0 else np.zeros(3))
    return dict(x_mean=stats['x_mean'], y_mean=stats['y_mean'],
                pls_coefficient=np.column_stack(coefficients), ridge_coefficient=np.column_stack(ridge),
                pls_directions=np.stack(rotations), pls_y_loadings=np.stack(loadings),
                ridge_fractions=fractions, rate_mean=rate_mean, rate_coefficient=rate_coefficient)


def predict(readout, frame, x):
    centered = x - readout['x_mean']
    return np.stack([
        centered @ readout['pls_coefficient'] + readout['y_mean'],
        centered @ readout['ridge_coefficient'] + readout['y_mean'],
        (frame.window_rate_hz.to_numpy() - readout['rate_mean'])[:, None]
        * readout['rate_coefficient'] + readout['y_mean'],
        np.broadcast_to(readout['y_mean'], (len(frame), len(AXES))),
    ], axis=1)


def aggregate_predictions(frame, prediction):
    base = frame.groupby('unit_id', sort=True).agg(
        global_unit_id=('global_unit_id', 'first'), region=('region', 'first'),
        cell_type=('cell_type', 'first'), probe=('device_name', 'first'),
        n_trials=('stored_trial_index', 'size'), mean_rate_hz=('window_rate_hz', 'mean'),
        n_conditions=('condition', 'nunique'))
    for axis in AXES:
        coordinate = f'ccf_{axis}'
        if frame.groupby('unit_id')[coordinate].nunique().max() != 1:
            raise ValueError('A neuron has inconsistent coordinate annotations')
        base[coordinate] = frame.groupby('unit_id')[coordinate].first()
    for method_index, method in enumerate(METHODS):
        averages = neuron_average(prediction[:, method_index], frame.unit_id.to_numpy())
        for axis_index, axis in enumerate(AXES):
            base[f'{method}_{axis}'] = averages[:, axis_index]
    return base.reset_index()


def metrics(y, predicted):
    residual = predicted - y
    variance = ((y - y.mean()) ** 2).sum()
    correlation = (np.corrcoef(y, predicted)[0, 1]
                   if np.std(y) > 1e-9 and np.std(predicted) > 1e-9 else np.nan)
    return dict(r2=1 - (residual ** 2).sum() / variance if variance > 1e-9 else np.nan,
                correlation=correlation, mae_um=np.abs(residual).mean(),
                rmse_um=np.sqrt((residual ** 2).mean()), bias_um=residual.mean())


def evaluate(neurons, session, evaluation, cfg):
    rows = []
    for region, part in [('all', neurons)] + list(neurons.groupby('region', sort=True)):
        if len(part) < 3:
            continue
        bootstrap = np.random.default_rng(int(cfg.seed)).integers(
            len(part), size=(int(cfg.bootstrap_draws), len(part)))
        for method in METHODS:
            for axis in AXES:
                y = part[f'ccf_{axis}'].to_numpy()
                pred = part[f'{method}_{axis}'].to_numpy()
                row = dict(recording=session.recording, date=session.label, animal=session.animal,
                           evaluation=evaluation, region=region, method=method, axis=axis,
                           neurons=len(part), **metrics(y, pred))
                sampled_y, residual = y[bootstrap], (pred - y)[bootstrap]
                variance = ((sampled_y - sampled_y.mean(1, keepdims=True)) ** 2).sum(1)
                valid = variance > 1e-9
                scores = 1 - (residual[valid] ** 2).sum(1) / variance[valid]
                row['r2_ci_low'], row['r2_ci_high'] = np.quantile(scores, [.025, .975]) if len(scores) else [np.nan] * 2
                row['mae_ci_low_um'], row['mae_ci_high_um'] = np.quantile(np.abs(residual).mean(1), [.025, .975])
                rows.append(row)
    return rows


def plot_results(scores, predictions, cfg):
    output = Path(cfg.output)
    transfer = scores.query("evaluation == 'transfer' and region == 'all'")
    dates = sorted(transfer.date.unique())
    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    for column, axis in enumerate(AXES):
        for row, (metric, label) in enumerate([
            ('r2', 'Held-out R²'), ('correlation', 'Within-recording correlation'), ('mae_um', 'Mean absolute error (µm)')]):
            ax = axes[row, column]
            for index, method in enumerate(METHODS):
                part = transfer.query('axis == @axis and method == @method').set_index('date').loc[dates]
                positions = np.arange(len(dates)) + (index - 1.5) * .16
                ax.plot(positions, part[metric], 'o', color=COLORS[method], label=method, ms=6)
                if metric in ('r2', 'mae_um'):
                    low, high = ('r2_ci_low', 'r2_ci_high') if metric == 'r2' else ('mae_ci_low_um', 'mae_ci_high_um')
                    ax.vlines(positions, part[low], part[high], color=COLORS[method], lw=1.4)
            ax.set(xticks=np.arange(len(dates)), xticklabels=[date[5:] for date in dates], ylabel=label)
            if metric == 'r2':
                # Preserve extreme extrapolation failures without hiding near-zero scores.
                ax.set_yscale('symlog', linthresh=.1, linscale=1.2)
                ax.set_ylabel('Held-out R² (symmetric-log scale)')
                ax.set_ylim(top=.15)
                lower = ax.get_ylim()[0]
                ticks = [v for v in [-100000, -10000, -1000, -100, -10, -1, -.1, 0, .1] if v >= lower]
                ax.set_yticks(ticks, labels=[f'{value:g}' for value in ticks])
            if metric == 'correlation':
                ax.set_ylim(-1.05, 1.05)
            if metric != 'mae_um':
                ax.axhline(0, color='black', lw=.8)
            if row == 0:
                source_r2 = scores.query("evaluation == 'source_oof' and region == 'all' and method == 'PLS5' and axis == @axis").iloc[0].r2
                ax.set_title(dict(ml='Medial–lateral', ap='Anterior–posterior', dv='Dorsal–ventral')[axis]
                             + f'\nSource held-neuron PLS5 R² = {source_r2:.2f}')
            ax.grid(alpha=.15)
            ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, bbox_to_anchor=(.5, .05), frameon=False)
    fig.suptitle('December 10 → other recordings: frozen CCF prediction', fontsize=20)
    fig.text(.5, .017, 'One prediction per neuron, averaged over active trials. Bars: 95% neuron-bootstrap intervals.\n'
             'All destinations: animal 754313. Encoder pretrained on source and destinations; CCF labels held out.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, .96))
    fig.savefig(output / 'coordinate_transfer_overview.png', dpi=int(cfg.dpi))
    plt.close(fig)

    fig, axes = plt.subplots(len(dates), 3, figsize=(15, 4.4 * len(dates)), squeeze=False)
    for row, date in enumerate(dates):
        part = predictions.query("date == @date and evaluation == 'transfer'")
        for column, axis in enumerate(AXES):
            ax = axes[row, column]
            for region, group in part.groupby('region'):
                ax.scatter(group[f'ccf_{axis}'] / 1000, group[f'PLS5_{axis}'] / 1000,
                           c={'CP': '#c99419', 'ACB': '#334b62'}[region], s=14, alpha=.7, label=region)
            values = part[[f'ccf_{axis}', f'PLS5_{axis}']].to_numpy() / 1000
            low, high = values.min(), values.max()
            padding = max((high - low) * .06, .005)
            bounds = (low - padding, high + padding)
            ax.plot(bounds, bounds, '--', color='#777777', lw=1)
            score = transfer.query("date == @date and axis == @axis and method == 'PLS5'").iloc[0]
            ax.set(xlim=bounds, ylim=bounds, xlabel=f'Measured {axis.upper()} (mm)',
                   ylabel=f'Predicted {axis.upper()} (mm)',
                   title=f'{date} · n={len(part)}\nR²={score.r2:.2f}, r={score.correlation:.2f}, MAE={score.mae_um:.0f} µm')
            ax.set_aspect('equal', adjustable='box')
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle('Five separate PLS directions per coordinate · unchanged December 10 readouts', fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(output / 'coordinate_transfer_scatter.png', dpi=int(cfg.dpi))
    plt.close(fig)


def run(cfg):
    require_compute()
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    if int(cfg.components) != 5:
        raise ValueError('This prespecified transfer analysis uses five PLS components per coordinate')
    torch.set_num_threads(int(cfg.cpu_threads))
    cfg.checkpoint_identity = checkpoint_identity(cfg.checkpoint)
    cfg.analysis = 'Separate source-only PLS5 and ridge; equal neuron training weight; mean active-trial prediction per neuron; raw CCF micrometers'
    cfg.validation = 'Source outer CV holds out whole neurons; ridge selected by inner source-neuron CV. Destination labels never select models.'
    OmegaConf.save(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)), output / 'config.yaml')
    source, destinations = inventory(cfg)
    print(f'Eligible destinations: {[session.label for session in destinations]}', flush=True)
    model, training, checkpoint = load_model(cfg.checkpoint, device=cfg.device)
    if checkpoint['epoch'] != cfg.expected_epoch or not np.isclose(training['sampling']['duration'], cfg.before_s + cfg.after_s):
        raise ValueError('Checkpoint epoch or input duration mismatch')
    del checkpoint
    frame, x, support = extract(cfg, source, model, training)
    print(f'Fitting source readouts: {len(frame):,} points, {frame.unit_id.nunique()} neurons.', flush=True)
    readout = fit_readouts(frame, x, cfg)
    np.savez_compressed(output / 'cache/frozen_source_readouts.npz', **readout,
                        unit_id=frame.unit_id.to_numpy(), stored_trial_index=frame.stored_trial_index.to_numpy())
    print(f'Frozen source ridge fractions: {readout["ridge_fractions"]}', flush=True)
    source_prediction = np.full((len(frame), len(METHODS), len(AXES)), np.nan)
    source_fold = np.full(len(frame), -1)
    for fold, (train, test) in enumerate(neuron_splits(frame, int(cfg.folds), int(cfg.seed))):
        fitted = fit_readouts(frame.iloc[train].reset_index(drop=True), x[train], cfg)
        source_prediction[test] = predict(fitted, frame.iloc[test], x[test])
        source_fold[test] = fold
        print(f'Source held-neuron validation fold {fold + 1}/{cfg.folds} complete.', flush=True)
    if not np.isfinite(source_prediction).all() or (source_fold < 0).any():
        raise ValueError('Incomplete source cross-validation')
    source_neurons = aggregate_predictions(frame, source_prediction)
    fold_lookup = pd.Series(source_fold, index=frame.unit_id).groupby(level=0).first()
    source_neurons['source_fold'] = source_neurons.unit_id.map(fold_lookup)
    rows = evaluate(source_neurons, source, 'source_oof', cfg)
    source_neurons = source_neurons.assign(recording=source.recording, date=source.label,
                                           animal=source.animal, evaluation='source_oof')
    predictions, supports, ranges = [source_neurons], [support], []
    source_bounds = frame[COORDINATES].agg(['min', 'max'])
    for session in destinations:
        target_frame, target_x, target_support = extract(cfg, session, model, training)
        target_prediction = predict(readout, target_frame, target_x)
        if not np.isfinite(target_prediction).all():
            raise ValueError('Nonfinite destination predictions')
        neurons = aggregate_predictions(target_frame, target_prediction)
        rows.extend(evaluate(neurons, session, 'transfer', cfg))
        neurons = neurons.assign(recording=session.recording, date=session.label,
                                 animal=session.animal, evaluation='transfer')
        for axis in AXES:
            field = f'ccf_{axis}'
            low, high = source_bounds[field]
            neurons[f'{axis}_outside_source_range'] = ~neurons[field].between(low, high)
            ranges.append(dict(recording=session.recording, axis=axis, source_min_um=low, source_max_um=high,
                               target_min_um=neurons[field].min(), target_max_um=neurons[field].max(),
                               fraction_outside_source_range=neurons[f'{axis}_outside_source_range'].mean()))
        predictions.append(neurons)
        supports.append(target_support)
        pd.DataFrame(rows).to_csv(output / 'coordinate_metrics.csv', index=False)
        pd.concat(predictions, ignore_index=True).to_csv(output / 'neuron_predictions.csv', index=False)
        pd.DataFrame(supports).to_csv(output / 'selection_support.csv', index=False)
        pd.DataFrame(ranges).to_csv(output / 'coordinate_coverage.csv', index=False)
        print(f'{session.label}: scored {len(neurons)} neurons.', flush=True)
    scores, predictions = pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)
    spatial = []
    for (recording, evaluation), part in predictions.groupby(['recording', 'evaluation']):
        for method in METHODS:
            errors = part[[f'{method}_{axis}' for axis in AXES]].to_numpy() - part[COORDINATES].to_numpy()
            distance = np.linalg.norm(errors, axis=1)
            spatial.append(dict(recording=recording, evaluation=evaluation, method=method, neurons=len(part),
                                mean_3d_error_um=distance.mean(), median_3d_error_um=np.median(distance)))
    pd.DataFrame(spatial).to_csv(output / 'spatial_errors.csv', index=False)
    plot_results(scores, predictions, cfg)
    print(scores.query("region == 'all' and method == 'PLS5'")[
        ['date', 'evaluation', 'axis', 'neurons', 'r2', 'correlation', 'mae_um']].to_string(index=False), flush=True)
    print(f'Saved transfer analysis to {output}', flush=True)
