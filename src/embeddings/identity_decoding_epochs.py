"""Matched-neuron linear animal/session probes at every saved NuCLR epoch."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.common.checkpoints import checkpoint_identity, load_checkpoint, load_model
from src.data.dataset import BrainsetsDataset
from src.data.io import require_compute
from src.embeddings.identity_pilot import extract


def neuron_splits(frame, seeds, n_splits):
    """Session-stratify so both identity targets have training/test support."""
    if frame.recording_id.value_counts().min() < n_splits:
        raise ValueError('Every recording needs at least n_splits neurons')
    splits = []
    for seed in seeds:
        folds = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            np.zeros(len(frame)), frame.recording_id))
        test_count = np.zeros(len(frame), dtype=int)
        for train, test in folds:
            if np.intersect1d(train, test).size:
                raise ValueError('Training and test neurons overlap')
            test_count[test] += 1
        if not np.all(test_count == 1):
            raise ValueError('Each neuron must be tested exactly once per repeat')
        splits.append(folds)
    return splits


def evaluate(values, frame, splits, cfg, epoch):
    """Fit preprocessing on training neurons only; pool out-of-fold predictions per repeat."""
    metrics, class_metrics, predictions = [], [], []
    for target, column in [('animal', 'animal'), ('session', 'recording_id')]:
        classes, labels = np.unique(frame[column].to_numpy(str), return_inverse=True)
        for repeat, folds in enumerate(splits):
            predicted = np.full(len(frame), -1, dtype=np.int16)
            iterations = []
            for train, test in folds:
                if len(np.unique(labels[train])) != len(classes):
                    raise ValueError('Training fold lacks a class')
                scaler = StandardScaler()
                train_values = scaler.fit_transform(values[train])
                test_values = scaler.transform(values[test])
                classifier = LogisticRegression(C=float(cfg.C), class_weight='balanced', solver='lbfgs',
                                                max_iter=int(cfg.max_iter), random_state=int(cfg.seeds[repeat]))
                with warnings.catch_warnings():
                    warnings.simplefilter('error', ConvergenceWarning)
                    classifier.fit(train_values, labels[train])
                predicted[test] = classifier.predict(test_values)
                iterations.append(int(classifier.n_iter_.max()))
            if (predicted < 0).any():
                raise ValueError('Missing out-of-fold predictions')
            metrics.append(dict(epoch=epoch, target=target, repeat=repeat, seed=cfg.seeds[repeat],
                                balanced_accuracy=balanced_accuracy_score(labels, predicted),
                                accuracy=accuracy_score(labels, predicted), chance=1/len(classes),
                                max_iterations=max(iterations), units=len(frame), classes=len(classes)))
            recalls = recall_score(labels, predicted, labels=np.arange(len(classes)), average=None, zero_division=0)
            class_metrics.extend(dict(epoch=epoch, target=target, repeat=repeat, label=label,
                                      recall=float(recalls[i]), neurons=int((labels == i).sum()))
                                 for i, label in enumerate(classes))
            predictions.append(predicted)
    return metrics, class_metrics, np.asarray(predictions)


def plot(metrics, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, target, color in zip(axes, ['animal', 'session'], ['#2870A8', '#B45E20']):
        group = metrics.loc[metrics.target.eq(target)]
        summary = group.groupby('epoch').balanced_accuracy.agg(['mean', 'min', 'max'])
        for _, repeat in group.groupby('repeat'):
            ax.plot(repeat.epoch, repeat.balanced_accuracy, color=color, alpha=.18, lw=.7)
        ax.fill_between(summary.index, summary['min'], summary['max'], color=color, alpha=.12,
                        label='Range over 3 CV partitions')
        ax.plot(summary.index, summary['mean'], 'o-', color=color, ms=3, lw=1.8, label='Mean balanced accuracy')
        chance = group.chance.iloc[0]
        trained = summary.loc[summary.index > 0, 'mean']
        epoch = int(trained.idxmin())
        score = float(trained.loc[epoch])
        ax.scatter(epoch, score, s=95, marker='*', color='#BD2041', zorder=5)
        ax.annotate(f'Lowest trained: epoch {epoch}\n{score:.1%}', xy=(epoch, score),
                    xytext=(.48, .16), textcoords='axes fraction', fontsize=11,
                    arrowprops=dict(arrowstyle='->', color='#BD2041'), color='#9A1835')
        ax.set(title=f'{target.capitalize()} ID · {int(group.classes.iloc[0])} classes · chance {chance:.1%}',
               xlabel='NuCLR training epoch (0 = untrained)', ylabel='Held-out-neuron balanced accuracy',
               ylim=(max(0, summary['min'].min()-.025), min(1, summary['max'].max()+.015)))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='lower right', fontsize=9, frameon=False)
        ax.grid(axis='y', color='#E6E9ED', lw=.7)
    fig.suptitle('Animal and session identity decoding across NuCLR training', fontsize=20, y=.995)
    fig.text(.5, .91, '1,016 CP/ACB neurons · 11 sessions · 128D neuron-mean embeddings · matched windows and CV splits',
             ha='center', fontsize=11)
    fig.text(.055, .025,
             'Linear logistic regression, balanced class weights, C=1. Training-fold standardization; 4-fold session-stratified neuron CV × 3 fixed seeds.\n'
             'Y-axes are zoomed. Shading shows split-to-split range, not a confidence interval. Held out from the decoder only; all sessions were used to train NuCLR.\n'
             'The smallest session has four neurons. Lower decoding means less linearly readable identity under this probe; it does not establish identity invariance.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.065, right=.98, bottom=.23, top=.80, wspace=.23)
    fig.savefig(output/'identity_decoding_across_epochs.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg):
    require_compute()
    run_dir, output = Path(cfg.run_dir).resolve(), Path(cfg.output).resolve()
    epochs = list(map(int, cfg.epochs))
    if not epochs or epochs != sorted(set(epochs)) or min(epochs) < 0:
        raise ValueError('Epochs must be increasing, unique, and nonnegative')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite decoding results: {output}')
    for epoch in epochs:
        if epoch > 0 and not (run_dir/'ckpt'/f'epoch_{epoch:04d}.pt').is_file():
            raise FileNotFoundError(f'Missing epoch {epoch} checkpoint')
    saved = load_checkpoint(run_dir/'ckpt/epoch_0010.pt')
    model_cfg = OmegaConf.create(saved['config'])
    torch.set_num_threads(int(cfg.cpu_threads))
    dataset = BrainsetsDataset(model_cfg.data, model_cfg.get('cohort'))
    if dataset.fingerprint != saved['data_fingerprint']:
        raise ValueError('Data selection differs from training')
    baseline = run_dir/'identity_analysis'
    metadata = pd.read_csv(baseline/'unit_metadata.csv', dtype={'animal': str})
    keep = metadata.included_in_analysis.to_numpy(bool)
    frame = metadata.loc[keep].reset_index(drop=True)
    if frame.duplicated(['recording_id', 'source_unit_row']).any():
        raise ValueError('Duplicate neuron identities')
    splits = neuron_splits(frame, list(cfg.seeds), int(cfg.n_splits))
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output/'config.yaml', resolve=True)
    cohort = frame[['recording_id', 'source_unit_row', 'id', 'animal', 'session']].copy()
    for repeat, folds in enumerate(splits):
        cohort[f'fold_repeat_{repeat}'] = -1
        for fold, (_, test) in enumerate(folds):
            cohort.loc[test, f'fold_repeat_{repeat}'] = fold
    cohort.to_csv(output/'neuron_folds.csv', index=False)
    all_metrics, all_classes, all_predictions = [], [], []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for epoch in epochs:
            if epoch in (0, 10):
                with np.load(baseline/'neuron_embeddings.npz') as arrays:
                    values = arrays['initial' if epoch == 0 else 'trained'][keep].astype(np.float64)
            else:
                previous = run_dir/'epoch_umaps'/f'epoch_{epoch:04d}'
                if (previous/'neuron_embeddings.npz').is_file():
                    current = pd.read_csv(previous/'unit_metadata.csv', dtype={'animal': str})
                    pd.testing.assert_frame_equal(metadata, current)
                    provenance = json.loads((previous/'provenance.json').read_text())
                    if provenance['data_fingerprint'] != dataset.fingerprint:
                        raise ValueError('Embedding cache uses different data')
                    with np.load(previous/'neuron_embeddings.npz') as arrays:
                        values = arrays['trained'][keep].astype(np.float64)
                else:
                    checkpoint = run_dir/'ckpt'/f'epoch_{epoch:04d}.pt'
                    model, _, state = load_model(checkpoint, device='cuda')
                    if state['data_fingerprint'] != dataset.fingerprint:
                        raise ValueError('Checkpoint uses different data')
                    cache = output/'cache'/f'epoch_{epoch:04d}'
                    cache.mkdir(parents=True)
                    with redirect_stdout(io.StringIO()):
                        current, values = extract([model], dataset, model_cfg, cache)
                    pd.testing.assert_frame_equal(frame, current, check_dtype=False)
                    pd.testing.assert_frame_equal(pd.read_csv(cache/'sampled_windows.csv'),
                                                  pd.read_csv(baseline/'sampled_windows.csv'))
                    (cache/'provenance.json').write_text(json.dumps({
                        **checkpoint_identity(checkpoint), 'epoch': epoch,
                        'data_fingerprint': dataset.fingerprint, 'matched_baseline_windows': True}, indent=2)+'\n')
                    del model, state
                    torch.cuda.empty_cache()
            values = np.asarray(values, dtype=np.float64)
            if values.shape != (len(frame), 128) or not np.isfinite(values).all():
                raise ValueError('Invalid embedding matrix')
            metrics, class_metrics, predictions = evaluate(values, frame, splits, cfg, epoch)
            all_metrics.extend(metrics)
            all_classes.extend(class_metrics)
            all_predictions.append(predictions)
            pd.DataFrame(all_metrics).to_csv(output/'decoding_metrics.csv', index=False)
            means = pd.DataFrame(metrics).groupby('target').balanced_accuracy.mean()
            print(f'Epoch {epoch:02d}: animal={means["animal"]:.2%}; session={means["session"]:.2%}', flush=True)
    metrics = pd.DataFrame(all_metrics)
    pd.DataFrame(all_classes).to_csv(output/'per_class_recall.csv', index=False)
    np.savez_compressed(output/'heldout_predictions.npz', epochs=np.asarray(epochs), predictions=np.asarray(all_predictions),
                        targets=np.asarray(['animal', 'session']), seeds=np.asarray(cfg.seeds),
                        animal_classes=np.unique(frame.animal), session_classes=np.unique(frame.recording_id))
    summary = metrics.groupby(['target', 'epoch']).agg(
        balanced_accuracy=('balanced_accuracy', 'mean'), split_min=('balanced_accuracy', 'min'),
        split_max=('balanced_accuracy', 'max'), accuracy=('accuracy', 'mean')).reset_index()
    summary.to_csv(output/'summary_by_epoch.csv', index=False)
    plot(metrics, output)
    for target, group in summary.loc[summary.epoch.gt(0)].groupby('target'):
        print(f'{target}: lowest trained epochs\n'+group.nsmallest(5, 'balanced_accuracy').to_string(index=False), flush=True)
    print(f'Completed: {output}', flush=True)
