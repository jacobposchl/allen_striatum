"""Cue-aligned pre/post population states and independent trial-level readouts."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording
from src.experiments.forecasting.data import ForecastRecording
from src.models.population_forecast import PopulationForecastNuCLR


TARGET_LABELS = {
    'choice': ['Left', 'Right'],
    'reward': ['Unrewarded', 'Rewarded'],
    'choice_reward': ['Left rewarded', 'Left unrewarded', 'Right rewarded', 'Right unrewarded'],
}


def trial_table(data, seconds_each_side):
    """Keep one valid response per trial; full pre/post support determines its split."""
    table = data.trials.loc[data.trials.usable & data.trials.animal_response.isin([0, 1])
                           & data.trials.rewarded.isin([0, 1])].copy()
    table = table.sort_values('goCue_start_time').reset_index(drop=True)
    table['window_start_s'] = table.goCue_start_time - seconds_each_side
    table['window_stop_s'] = table.goCue_start_time + seconds_each_side
    high = data.origin + data.counts.shape[1] * data.bin_size
    table = table.loc[table.window_start_s.ge(data.origin) & table.window_stop_s.le(high)].reset_index(drop=True)
    if table.empty or table.stored_trial_index.duplicated().any():
        raise ValueError('Need unique, valid cue-centered trials')
    if (table.window_start_s.to_numpy()[1:] < table.window_stop_s.to_numpy()[:-1]).any():
        raise ValueError('Cue-centered trial windows overlap; cannot treat these as independent trial supports')
    table['choice'] = table.animal_response.astype(int)
    table['reward'] = table.rewarded.astype(int)
    table['choice_reward'] = 2 * table.choice + (1 - table.reward)
    table['partition'], table['temporal_block'] = 'boundary_gap', -1
    for interval in data.partitions.itertuples():
        selected = table.window_start_s.ge(interval.start_s) & table.window_stop_s.le(interval.stop_s)
        table.loc[selected, 'partition'] = interval.partition
        table.loc[selected, 'temporal_block'] = interval.block
    for partition in ['probe', 'test']:
        for target, names in TARGET_LABELS.items():
            if set(table.loc[table.partition.eq(partition), target]) != set(range(len(names))):
                raise ValueError(f'{partition} lacks a class for {target}')
    return table


def cue_counts(recording, units, cues, bins_each_side, bin_size):
    """Bin original spike times exactly relative to each cue, without grid rounding."""
    edges = (np.asarray(cues)[:, None] + float(recording.info['clock']['origin_s'])
             + np.arange(-bins_each_side, bins_each_side + 1)[None] * bin_size)
    counts = np.empty((len(cues), len(units), 2 * bins_each_side), dtype=np.uint16)
    for column, source_row in enumerate(units.source_unit_row):
        values = np.diff(np.searchsorted(recording.spikes(int(source_row)), edges, side='left'), axis=1)
        if values.max(initial=0) > np.iinfo(np.uint16).max:
            raise ValueError('Spike count overflow')
        counts[:, column] = values
    return counts


@torch.inference_mode()
def encode_trials(model, counts, batch_size, device):
    """Concatenate two 32D states in pre-cue, post-cue order; one row per trial."""
    half = model.time_bins
    if counts.shape[-1] != 2 * half:
        raise ValueError('Expected two complete model contexts')
    features = []
    model.eval()
    for start in range(0, len(counts), batch_size):
        batch = torch.as_tensor(counts[start:start + batch_size], dtype=torch.float32, device=device)
        before = model(batch[..., :half]).population_state
        after = model(batch[..., half:]).population_state
        features.append(torch.cat((before, after), dim=-1).cpu().numpy())
    result = np.concatenate(features)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite trial features')
    return result


def bootstrap_scores(labels, predictions, groups, n_classes, repeats, seed):
    """Resample complete held-out time segments; require all classes per replicate."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    indices_by_group = {group: np.flatnonzero(groups == group) for group in unique}
    scores = []
    for _ in range(repeats):
        indices = np.concatenate([indices_by_group[group] for group in rng.choice(unique, len(unique), replace=True)])
        y, predicted = labels[indices], predictions[indices]
        if len(np.unique(y)) == n_classes:
            scores.append(np.mean([(predicted[y == label] == label).mean() for label in range(n_classes)]))
    if not scores:
        raise ValueError('No complete-class bootstrap samples')
    return np.quantile(scores, [.025, .975]), len(scores)


def fit_probes(cfg, table, features, output):
    fit = np.flatnonzero(table.partition.eq('probe'))
    test = np.flatnonzero(table.partition.eq('test'))
    if set(fit) & set(test):
        raise ValueError('Probe fit and test overlap')
    groups = table.temporal_block.to_numpy()[test]
    scores, predictions, confusions, class_counts = [], [], [], []
    models = {}
    for target, names in TARGET_LABELS.items():
        labels = table[target].to_numpy(int)
        for partition, indices in [('probe', fit), ('test', test)]:
            for label, name in enumerate(names):
                class_counts.append(dict(target=target, partition=partition, label=name,
                                         count=int((labels[indices] == label).sum())))
        for representation, values in features.items():
            readout = make_pipeline(StandardScaler(), LogisticRegression(
                C=cfg.probe.logistic_c, class_weight='balanced', max_iter=cfg.probe.max_iter,
                random_state=cfg.seed))
            readout.fit(values[fit], labels[fit])
            if np.max(readout[-1].n_iter_) >= cfg.probe.max_iter:
                raise RuntimeError(f'Linear probe did not converge: {target}/{representation}')
            probabilities = readout.predict_proba(values[test])
            predicted = readout.classes_[probabilities.argmax(axis=1)]
            y = labels[test]
            interval, valid_bootstraps = bootstrap_scores(y, predicted, groups, len(names),
                                                         cfg.probe.bootstrap_repeats, cfg.seed)
            auc = (roc_auc_score(y, probabilities[:, 1]) if len(names) == 2
                   else roc_auc_score(y, probabilities, multi_class='ovr', average='macro'))
            scores.append(dict(target=target, representation=representation, dimensions=values.shape[1],
                               fit_trials=len(fit), test_trials=len(test), chance=1 / len(names),
                               accuracy=accuracy_score(y, predicted), balanced_accuracy=balanced_accuracy_score(y, predicted),
                               balanced_accuracy_ci_low=interval[0], balanced_accuracy_ci_high=interval[1],
                               macro_f1=f1_score(y, predicted, average='macro'), roc_auc=auc,
                               valid_bootstrap_repeats=valid_bootstraps))
            matrix = confusion_matrix(y, predicted, labels=np.arange(len(names)))
            for actual, actual_name in enumerate(names):
                for prediction, predicted_name in enumerate(names):
                    confusions.append(dict(target=target, representation=representation,
                                           actual=actual_name, predicted=predicted_name,
                                           count=int(matrix[actual, prediction]),
                                           fraction=matrix[actual, prediction] / matrix[actual].sum()))
            for row, trial_row in enumerate(test):
                entry = dict(target=target, representation=representation,
                             trial_index=int(table.stored_trial_index.iloc[trial_row]),
                             temporal_block=int(groups[row]), actual=int(y[row]), predicted=int(predicted[row]))
                entry.update({f'probability_{i}': float(value) for i, value in enumerate(probabilities[row])})
                predictions.append(entry)
            models[f'{target}/{representation}'] = readout
    scores = pd.DataFrame(scores)
    scores.to_csv(output / 'probe_scores.csv', index=False)
    pd.DataFrame(predictions).to_csv(output / 'probe_predictions.csv', index=False)
    pd.DataFrame(confusions).to_csv(output / 'probe_confusions.csv', index=False)
    pd.DataFrame(class_counts).to_csv(output / 'probe_class_counts.csv', index=False)
    joblib.dump(dict(models=models, target_labels=TARGET_LABELS,
                     feature_definition='concatenated pre-cue and post-cue dynamic states'), output / 'linear_probes.joblib')
    return scores, pd.DataFrame(confusions)


def run(cfg):
    require_compute()
    if min(cfg.batch_size, cfg.cpu_threads, cfg.seconds_each_side, cfg.probe.logistic_c,
           cfg.probe.bootstrap_repeats) <= 0:
        raise ValueError('Invalid positive setting')
    torch.set_num_threads(cfg.cpu_threads)
    saved = torch.load(cfg.checkpoint, map_location='cpu', weights_only=False)
    training = OmegaConf.create(saved['config'])
    data = ForecastRecording(training, cfg.recording)
    expected = saved['recordings'][data.info['id']]
    if (expected['source_identity'] != data.source_identity
            or expected['source_unit_rows'] != data.units.source_unit_row.to_list()):
        raise ValueError('Recording identity or selected units differ from training')
    if not np.isclose(cfg.seconds_each_side, data.context_bins * data.bin_size):
        raise ValueError('Each half of the trial window must equal the trained context duration')
    table = trial_table(data, cfg.seconds_each_side)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output / 'trials.csv', index=False)
    print(f'{len(table)} trial points; split counts: {table.partition.value_counts().to_dict()}', flush=True)
    with Recording(data.info['recording_h5']) as recording:
        counts = cue_counts(recording, data.units, table.goCue_start_time.to_numpy(),
                            data.context_bins, data.bin_size)
    model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device)
    model.load_state_dict(saved['model'], strict=True)
    features = dict(dynamic=encode_trials(model, counts, cfg.batch_size, cfg.device))
    del model
    torch.manual_seed(training.seed)
    untrained = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device)
    features['untrained_dynamic'] = encode_trials(untrained, counts, cfg.batch_size, cfg.device)
    features['time_and_history'] = table[['goCue_start_time', 'previous_left', 'previous_right', 'previous_reward']].to_numpy(float)
    del untrained, counts
    np.savez_compressed(output / 'trial_features.npz', **features)
    scores, confusions = fit_probes(cfg, table, features, output)
    print(scores.loc[scores.representation.eq('dynamic')].to_string(index=False), flush=True)
    import umap
    print('Fitting label-free UMAP: one 64D point per trial...', flush=True)
    coordinates = umap.UMAP(n_neighbors=int(cfg.umap.neighbors), min_dist=float(cfg.umap.min_dist),
                            metric=cfg.umap.metric, random_state=int(cfg.seed), n_jobs=1).fit_transform(features['dynamic'])
    if coordinates.shape != (len(table), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid UMAP coordinates')
    table['umap_1'], table['umap_2'] = coordinates.T
    table.to_csv(output / 'coordinates.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(checkpoint_sha256=sha256(Path(cfg.checkpoint)), checkpoint_epoch=saved['epoch'],
                    source_identity=data.source_identity, recording_id=data.info['id'],
                    units=len(data.units), trial_points=len(table), dimensions=features['dynamic'].shape[1],
                    feature_definition='concatenate state([-1,0) seconds), state([0,+1) seconds) relative to exact cue',
                    label_mapping=TARGET_LABELS, umap_version=umap.__version__,
                    umap_scope='all valid trials, descriptive only; no labels used',
                    probe_scope='64D original states; scaler/readout fit on probe partition, score on test partition',
                    uncertainty='95% percentile interval, resample full test temporal segments',
                    interpretation='Post-cue features include choice/outcome; four-way decoding is a joint-label task, not a test of statistical interaction')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.forecasting.cue_trial_plots import plot_results
    plot_results(table, scores, confusions, output, data.info)
    print(f'Saved cue-centered UMAPs and linear probes: {output}', flush=True)
