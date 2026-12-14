"""Held-out forecasting and fixed linear choice probes; labels never train NuCLR."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.io import require_compute
from src.experiments.forecasting.data import ForecastRecording
from src.models.population_forecast import PopulationForecastNuCLR, poisson_nll


@torch.no_grad()
def extract_features(cfg, data, model, windows):
    model.eval()
    device = next(model.parameters()).device
    features = {name: [] for name in ('dynamic', 'static_population_mean', 'recent_unit_rates',
                                      'context_unit_rates', 'population_rate')}
    recent = int(round(cfg.evaluation.rate_window_s / data.bin_size))
    if not 0 < recent <= data.context_bins:
        raise ValueError('Rate-control duration must be within the model context')
    for start in range(0, len(windows), cfg.batch_size):
        ends = windows.end_bin.iloc[start:start + cfg.batch_size].to_numpy()
        counts = data.windows(ends, device)
        encoded = model(counts)
        features['dynamic'].append(encoded.population_state.cpu().numpy())
        features['static_population_mean'].append(encoded.embedding.mean(1).cpu().numpy())
        rates = counts[..., -recent:].mean(-1) / data.bin_size
        features['recent_unit_rates'].append(rates.cpu().numpy())
        features['context_unit_rates'].append((counts.mean(-1) / data.bin_size).cpu().numpy())
        features['population_rate'].append(rates.mean(-1, keepdim=True).cpu().numpy())
    result = {name: np.concatenate(values) for name, values in features.items()}
    result['time_and_history'] = windows[['end_s', 'previous_left', 'previous_right',
                                        'previous_reward']].to_numpy(float)
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError('Nonfinite evaluation features')
    return result


def block_bootstrap(labels, probabilities, repeats, block_size, seed, groups=None):
    """Resample held-out temporal segments; single-segment runs use moving blocks."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    values = []
    correct = (probabilities >= .5) == labels
    unique = np.unique(groups) if groups is not None else []
    for _ in range(repeats):
        if len(unique) > 1:
            sampled = rng.choice(unique, len(unique), replace=True)
            indices = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        else:
            starts = rng.integers(n, size=int(np.ceil(n / block_size)))
            indices = ((starts[:, None] + np.arange(block_size)) % n).ravel()[:n]
        left = labels[indices] == 0
        if left.any() and (~left).any():
            values.append(.5 * (correct[indices][left].mean() + correct[indices][~left].mean()))
    if not values:
        raise ValueError('No valid two-class bootstrap resamples')
    return np.quantile(values, [.025, .975])


def score_choices(cfg, windows, features):
    rows, predictions = [], []
    for offset, group in windows.groupby('offset_s', sort=True):
        fit = group.index[group.partition.eq('probe')].to_numpy()
        test = group.index[group.partition.eq('test')].to_numpy()
        y_fit, y_test = windows.choice.to_numpy()[fit], windows.choice.to_numpy()[test]
        for name, values in features.items():
            probe = make_pipeline(StandardScaler(), LogisticRegression(
                C=cfg.evaluation.logistic_c, class_weight='balanced', max_iter=2000,
                random_state=cfg.seed))
            probe.fit(values[fit], y_fit)
            probabilities = probe.predict_proba(values[test])[:, 1]
            score = balanced_accuracy_score(y_test, probabilities >= .5)
            ci = block_bootstrap(y_test, probabilities, cfg.evaluation.bootstrap_repeats,
                                 cfg.evaluation.bootstrap_block_trials, cfg.seed,
                                 windows.temporal_block.to_numpy()[test] if 'temporal_block' in windows else None)
            # These circular shifts describe a serial-dependence-preserving null.
            # They are not independent replicates or multiplicity-adjusted tests.
            predicted = probabilities >= .5
            null = []
            for shift in range(1, len(y_test)):
                shifted = np.roll(y_test, shift)
                null.append(.5 * ((~predicted[shifted == 0]).mean() + predicted[shifted == 1].mean()))
            rows.append(dict(representation=name, offset_s=offset, fit_trials=len(fit),
                             test_trials=len(test), test_left=int((y_test == 0).sum()),
                             test_right=int((y_test == 1).sum()), balanced_accuracy=score,
                             roc_auc=roc_auc_score(y_test, probabilities), ci_low=ci[0], ci_high=ci[1],
                             circular_shift_null_mean=np.mean(null),
                             circular_shift_null_95=np.quantile(null, .95),
                             circular_shift_tail_fraction=(1 + np.sum(np.asarray(null) >= score)) / len(y_test)))
            for index, probability in zip(test, probabilities):
                predictions.append(dict(trial_id=windows.loc[index, 'trial_id'],
                                        trial_index=windows.loc[index, 'trial_index'],
                                        representation=name, offset_s=offset,
                                        choice=windows.loc[index, 'choice'], probability_right=probability))
    return pd.DataFrame(rows), pd.DataFrame(predictions)


@torch.no_grad()
def score_forecasts(cfg, data, model):
    """Fixed disjoint contexts and futures; identity references use train activity only."""
    device = next(model.parameters()).device
    reference_starts = np.concatenate([np.linspace(a, b - data.context_bins, 8).astype(int)
                                       for a, b in data.domains['train']])
    references = []
    for start in reference_starts:
        references.append(model(data.windows([start + data.context_bins], device)).projection[0])
    records = []
    state_diagnostics = []
    for partition in ('probe', 'test'):
        starts = np.concatenate([np.arange(low, high - data.context_bins - data.future_bins + 1,
                                          data.context_bins + data.future_bins)
                                 for low, high in data.domains[partition]])
        states = []
        for start in range(0, len(starts), cfg.batch_size):
            ends = starts[start:start + cfg.batch_size] + data.context_bins
            states.append(model(data.windows(ends, device)).population_state)
        states = torch.cat(states)
        state_diagnostics.append(dict(partition=partition, windows=len(starts),
                                      dynamic_std_mean=states.std(0).mean().item(),
                                      dynamic_norm_mean=states.norm(dim=-1).mean().item()))
        # A deterministic half-segment shift breaks state/target alignment while
        # retaining identities and the marginal distribution of dynamic states.
        shuffled = states.roll(len(states) // 2, 0)
        for i, start in enumerate(starts):
            end = start + data.context_bins
            target = torch.as_tensor(data.counts[:, end:end + data.future_bins],
                                     dtype=torch.float32, device=device)
            earlier = np.flatnonzero(reference_starts + data.context_bins <= start)
            if not len(earlier):
                raise ValueError('No earlier training reference for held-out forecast')
            identity = references[earlier[i % len(earlier)]]
            own = model.forecaster(identity, states[i].expand(len(data.units), -1))
            wrong = model.forecaster(identity, shuffled[i].expand(len(data.units), -1))
            mean = torch.as_tensor(data.train_mean, device=device).clamp_min(1e-6)[:, None].expand_as(target)
            recent = torch.as_tensor(data.counts[:, start:end].mean(1),
                                     dtype=torch.float32, device=device).clamp_min(1e-6)[:, None].expand_as(target)
            methods = [('forecast', own), ('shifted_dynamic', wrong),
                       ('train_unit_mean', mean), ('context_unit_mean', recent)]
            if cfg.evaluation.get('forecast_prior_s', 0) > 0:
                prior_bins = cfg.evaluation.forecast_prior_s / data.bin_size
                counts = torch.as_tensor(data.counts[:, start:end].sum(1), dtype=torch.float32, device=device)
                shrunk = ((counts[:, None] + prior_bins * mean) / (data.context_bins + prior_bins)).clamp_min(1e-6)
                methods.append(('shrunk_context_mean', shrunk))
            for name, prediction in methods:
                records.append(dict(partition=partition, window=i,
                                    context_start_s=data.origin + start * data.bin_size,
                                    representation=name, nll=poisson_nll(prediction, target).mean().item(),
                                    observed_mean_count=target.mean().item(),
                                    predicted_mean_count=prediction.mean().item()))
    return pd.DataFrame(records), pd.DataFrame(state_diagnostics)


def plot_results(output, history, scores, forecasts, windows, features):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'dynamic': '#186e9c', 'untrained_dynamic': '#999999',
              'recent_unit_rates': '#bc6522', 'context_unit_rates': '#9b8525',
              'population_rate': '#a74f6a', 'static_population_mean': '#39866a',
              'time_and_history': '#755799'}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    axes[0, 0].plot(history.epoch, history.forecast_nll, 'o-', color=colors['dynamic'])
    axes[0, 0].set(xlabel='Epoch', ylabel='Training Poisson NLL / neuron / bin', title='Ten-epoch forecasting pilot')
    grouped = forecasts.loc[forecasts.partition.eq('test')].groupby('representation').nll.mean()
    axes[0, 1].bar(np.arange(len(grouped)), grouped, color=['#999999', '#186e9c', '#a74f6a', '#bc6522'])
    axes[0, 1].set_xticks(np.arange(len(grouped)), [x.replace('_', '\n') for x in grouped.index], fontsize=9)
    axes[0, 1].set(ylabel='Test Poisson NLL / neuron / bin', title='Forecasting unseen activity (lower is better)')
    for name, group in scores.groupby('representation'):
        axes[1, 0].plot(group.offset_s, group.balanced_accuracy, 'o-', label=name.replace('_', ' '),
                        color=colors[name], linewidth=2 if name == 'dynamic' else 1)
    dynamic = scores.loc[scores.representation.eq('dynamic')].sort_values('offset_s')
    axes[1, 0].fill_between(dynamic.offset_s, dynamic.ci_low, dynamic.ci_high, color=colors['dynamic'], alpha=.12)
    axes[1, 0].axhline(.5, color='black', linestyle='--', linewidth=1)
    axes[1, 0].axvline(0, color='black', linestyle=':', linewidth=1)
    axes[1, 0].set(xlabel='Context end relative to choice (s)', ylabel='Test balanced accuracy',
                   ylim=(.3, 1), title='Left/right decoding: fixed readout, held-out time')
    axes[1, 0].legend(fontsize=7, loc='upper left')
    display_offset = min(windows.offset_s.unique(), key=lambda x: abs(x - .5))
    fit = windows.partition.eq('probe')
    projection = make_pipeline(StandardScaler(), PCA(n_components=2))
    projection.fit(features['dynamic'][fit])
    coordinates = projection.transform(features['dynamic'])
    test = windows.partition.eq('test') & windows.offset_s.eq(display_offset)
    for choice, label, color in [(0, 'Left', '#316dba'), (1, 'Right', '#d4782e')]:
        selected = test & windows.choice.eq(choice)
        axes[1, 1].scatter(*coordinates[selected].T, s=28, alpha=.7, color=color, label=label)
    axes[1, 1].set(xlabel='PC 1', ylabel='PC 2', title=f'Test dynamic states at choice {display_offset:+g} s\nPCA fitted on readout-training segment')
    axes[1, 1].legend()
    fig.savefig(output / 'pilot_summary.png', dpi=170)
    plt.close(fig)
    points = windows.copy()
    points['pc1'], points['pc2'] = coordinates.T
    points.to_csv(output / 'dynamic_pca.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for choice, label, color in [(0, 'Left', '#316dba'), (1, 'Right', '#d4782e')]:
        group = points.loc[points.partition.eq('test') & points.choice.eq(choice)]
        for axis, component in zip(axes, ['pc1', 'pc2']):
            summary = group.groupby('offset_s')[component].agg(['mean', 'sem'])
            axis.errorbar(summary.index, summary['mean'], yerr=summary['sem'], color=color,
                          marker='o', label=label)
            axis.set(xlabel='Context end relative to choice (s)', ylabel=component.upper())
            axis.axvline(0, color='black', linestyle=':', linewidth=1)
    axes[0].legend()
    fig.suptitle('Held-out dynamic trajectories · mean ± trial SEM (descriptive)')
    fig.savefig(output / 'dynamic_trajectories.png', dpi=170)
    plt.close(fig)


def evaluate_run(cfg, data, model, output, history=None):
    output = Path(output)
    model.eval()
    windows = data.choice_windows(cfg.evaluation.choice_offsets_s)
    windows['temporal_block'] = -1
    for interval in data.partitions.itertuples():
        selected = (windows.partition.eq(interval.partition)
                    & windows.end_bin.ge(interval.start_bin + data.context_bins)
                    & windows.end_bin.le(interval.stop_bin - data.future_bins))
        windows.loc[selected, 'temporal_block'] = interval.block
    if windows.temporal_block.lt(0).any():
        raise ValueError('A choice window has no complete held-out temporal segment')
    print(f'Evaluating {windows.groupby("partition").trial_id.nunique().to_dict()} held-out trials', flush=True)
    features = extract_features(cfg, data, model, windows)
    # Same seed and initialization as epoch zero, with no behavior supervision.
    torch.manual_seed(cfg.seed)
    untrained = PopulationForecastNuCLR(**OmegaConf.to_container(cfg.model)).to(next(model.parameters()).device)
    features['untrained_dynamic'] = extract_features(cfg, data, untrained, windows)['dynamic']
    del untrained
    windows.to_csv(output / 'choice_windows.csv', index=False)
    np.savez_compressed(output / 'choice_features.npz', **features)
    scores, predictions = score_choices(cfg, windows, features)
    scores.to_csv(output / 'choice_scores.csv', index=False)
    predictions.to_csv(output / 'choice_predictions.csv', index=False)
    forecasts, diagnostics = score_forecasts(cfg, data, model)
    forecasts.to_csv(output / 'forecast_windows.csv', index=False)
    diagnostics.to_csv(output / 'dynamic_diagnostics.csv', index=False)
    summary = forecasts.groupby(['partition', 'representation']).nll.agg(['mean', 'std', 'count']).reset_index()
    summary.to_csv(output / 'forecast_scores.csv', index=False)
    plot_results(output, pd.read_csv(output / 'training.csv') if history is None else history,
                 scores, forecasts, windows, features)
    print(scores.loc[scores.representation.eq('dynamic')].to_string(index=False), flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f'Completed: {output}', flush=True)
    return scores, forecasts, windows


def load_and_evaluate(output):
    require_compute()
    output = Path(output)
    saved = torch.load(output / 'checkpoint.pt', map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(saved['config'])
    torch.set_num_threads(cfg.cpu_threads)
    model = PopulationForecastNuCLR(**OmegaConf.to_container(cfg.model)).to(cfg.device)
    model.load_state_dict(saved['model'], strict=True)
    if 'recordings' in saved:
        from src.experiments.forecasting.data import load_recordings, recording_identity
        from src.experiments.forecasting.cohort import evaluate_cohort
        records, _ = load_recordings(cfg)
        if recording_identity(records) != saved['recordings']:
            raise ValueError('Evaluation cohort or selected units differ from training')
        evaluate_cohort(cfg, records, model, output)
    else:
        # The initial single-recording checkpoint remains a supported analysis artifact.
        data = ForecastRecording(cfg)
        if (data.source_identity != saved['source_identity']
                or data.units.source_unit_row.to_list() != saved['source_unit_rows']):
            raise ValueError('Evaluation recording or selected units differ from training')
        evaluate_run(cfg, data, model, output)
