"""Compare outcome weights in common embedding coordinates and their transfer behavior."""
from pathlib import Path
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score

from .bout_outcome_transfer import load_cache
from .bout_embedding_decoding import ridge_grid, far_from


def cosine(a, b):
    return float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)))


def run(cfg):
    source, transfer = Path(cfg.source), Path(cfg.output)
    output = transfer/'direction_comparison'
    output.mkdir(exist_ok=True)
    protocol = OmegaConf.load(source/'task_decoding/config.yaml')
    signature = OmegaConf.load(source/'config.yaml').encoder_signature
    sessions = [('dec10', 'December 10', source)] + [(s.name, s.label, Path(cfg.embedding_root)/s.name) for s in cfg.sessions]
    directions, fixed_directions, intercepts, pooled, targets = [], [], [], [], []
    stability, selections, fold_weights = [], [], []
    for name, label, path in sessions:
        if OmegaConf.load(path/'config.yaml').encoder_signature != signature:
            raise ValueError('All directions must use the same encoder')
        trials, _, rows, _, x = load_cache(path)
        n = len(trials)
        target = trials.rewarded.to_numpy(float)
        if name == 'dec10':
            assignments = pd.read_csv(source/'task_decoding/trial_folds.csv')
            np.testing.assert_array_equal(assignments.trial_index, trials.stored_trial_index)
            folds, ranks = assignments.outer_fold.to_numpy(), assignments.canonical_choice_rank.to_numpy()
        else:
            assignments = pd.read_csv(transfer/'within_session'/f'{name}_trial_predictions.csv')
            np.testing.assert_array_equal(assignments.stored_trial_index, trials.stored_trial_index)
            folds, ranks = assignments.fold.to_numpy(), np.arange(n)
        counts = np.bincount(rows, minlength=n)
        weights = 1/counts[rows]
        errors = np.zeros(len(protocol.alphas))
        fold_parameters = []
        for fold in np.unique(folds):
            test = folds == fold
            train = ~test & far_from(ranks, test, int(protocol.purge_trials))
            prediction, params = ridge_grid(x, target[rows], weights, train[rows], test[rows],
                                             protocol.alphas, return_parameters=True)
            errors += np.sum(weights[test[rows], None]*(prediction-target[rows[test[rows]], None])**2, axis=0)
            fold_parameters.append(params['direction'])
        best = int(np.argmin(errors))
        alpha = float(protocol.alphas[best])
        all_rows = np.ones(len(rows), bool)
        _, params = ridge_grid(x, target[rows], weights, all_rows, all_rows, [alpha, .001], return_parameters=True)
        direction = params['direction'][:, 0]
        intercept = float(params['intercept'][0])
        if name == 'dec10':
            with np.load(transfer/'cache/frozen_decoder.npz') as saved:
                np.testing.assert_allclose(direction, saved['direction'], atol=1e-8)
                np.testing.assert_allclose(intercept, saved['intercept'], atol=1e-8)
        directions.append(direction)
        fixed_directions.append(params['direction'][:, 1])
        intercepts.append(intercept)
        trial_vectors = np.zeros((n, x.shape[1]))
        np.add.at(trial_vectors, rows, x)
        trial_vectors /= counts[:, None]
        pooled.append(trial_vectors)
        targets.append(target)
        selections.extend(dict(session=name, alpha=float(a), validation_mse=float(e/n), selected=i == best)
                          for i, (a, e) in enumerate(zip(protocol.alphas, errors)))
        fold_vectors = np.array([p[:, best] for p in fold_parameters])
        fold_weights.extend(dict(session=name, fold=int(fold), **{f'd{j}':v for j,v in enumerate(w)})
                            for fold,w in zip(np.unique(folds), fold_vectors))
        pair_cos = [cosine(a, b) for i,a in enumerate(fold_vectors) for b in fold_vectors[i+1:]]
        stability.append(dict(session=name, alpha=alpha, intercept=intercept, weight_norm=np.linalg.norm(direction),
            fold_pair_cosine_mean=np.mean(pair_cos), fold_pair_cosine_min=np.min(pair_cos), fold_pair_cosine_max=np.max(pair_cos)))
        print(f'{label}: alpha={alpha:g}; mean fold-direction cosine={np.mean(pair_cos):.3f}', flush=True)
    directions, fixed_directions = np.array(directions), np.array(fixed_directions)
    normalized = directions/np.linalg.norm(directions, axis=1, keepdims=True)
    fixed_normalized = fixed_directions/np.linalg.norm(fixed_directions, axis=1, keepdims=True)
    names, labels = [s[0] for s in sessions], [s[1] for s in sessions]
    similarity = normalized @ normalized.T
    fixed_similarity = fixed_normalized @ fixed_normalized.T
    for filename, matrix in [('direction_cosine', similarity), ('fixed_alpha_cosine', fixed_similarity)]:
        pd.DataFrame(matrix, index=names, columns=names).to_csv(output/f'{filename}.csv')
    pd.DataFrame(directions.T, columns=names).rename_axis('dimension').to_csv(output/'decoder_weights.csv')
    pd.DataFrame(stability).to_csv(output/'direction_stability.csv', index=False)
    pd.DataFrame(selections).to_csv(output/'regularization.csv', index=False)
    pd.DataFrame(fold_weights).to_csv(output/'fold_weights.csv', index=False)
    transfer_auc = np.full((4,4), np.nan)
    diagnostics = []
    for j,(vectors,target) in enumerate(zip(pooled,targets)):
        local_scores = vectors @ directions[j]+intercepts[j]
        for i in range(4):
            scores = vectors @ directions[i]+intercepts[i]
            if i != j:
                transfer_auc[i,j] = roc_auc_score(target, scores)
            diagnostics.append(dict(source=names[i], target=names[j], descriptive_same_session=i == j,
                reward_mean_score=scores[target == 1].mean(), omission_mean_score=scores[target == 0].mean(),
                score_std=scores.std(), mean_score=scores.mean(),
                score_correlation_with_local=np.corrcoef(scores,local_scores)[0,1],
                reward_minus_omission_score=scores[target == 1].mean()-scores[target == 0].mean()))
    pd.DataFrame(transfer_auc, index=names, columns=names).to_csv(output/'cross_session_auc.csv')
    pd.DataFrame(diagnostics).to_csv(output/'score_diagnostics.csv', index=False)
    plot(similarity, fixed_similarity, transfer_auc, labels, output)
    (output/'methods.txt').write_text(
        'Full-session ridge outcome weights fitted separately in four sessions using the same frozen encoder.\n'
        'Per-vector L2 normalization; each trial has equal weight. All choices pooled. Source-only purged five-block CV chooses alpha.\n'
        'Feature standardization undone in coefficients: score = normalized embedding dot raw-coordinate weight + intercept.\n'
        'Cosines compare signed raw-coordinate weights, always positive for reward. No intercept in cosine; no sign alignment.\n'
        'Sensitivity comparison refits all sessions at common alpha=0.001 (the December 10 selected alpha).\n'
        'Fold stability uses five leave-block-out weights at the full-session-selected alpha; overlapping training sets, descriptive only.\n'
        'Off-diagonal transfer AUC uses frozen source weights on all target trials, averaging active neuron scores per trial.\n'
        'Diagonal AUC omitted: final fits are in-sample. Prior nested CV remains the valid within-session performance estimate.\n'
        'Score correlations with local full-session decoder are descriptive, not held-out prediction metrics.\n'
        'Weight cosine depends on feature geometry, covariance and regularization; it does not by itself identify a biological mechanism.\n')
    print('Selected-alpha cosine:\n', pd.DataFrame(similarity,index=names,columns=names).round(3).to_string())
    print('Common-alpha cosine:\n', pd.DataFrame(fixed_similarity,index=names,columns=names).round(3).to_string())
    print('Transfer AUC:\n',pd.DataFrame(transfer_auc,index=names,columns=names).round(3).to_string())
    print(pd.DataFrame(diagnostics).query("source == 'dec10'").to_string(index=False))


def plot(similarity, fixed, auc, labels, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(16,5.7))
    for ax, matrix, title, is_auc in zip(axes, [similarity,fixed,auc],
            ['Outcome-direction cosine','Cosine at common regularization','Frozen cross-session outcome AUC'], [False,False,True]):
        im=ax.imshow(matrix,vmin=0 if is_auc else -1,vmax=1,cmap='viridis' if is_auc else 'RdBu_r')
        ax.set_xticks(range(4),labels,rotation=35,ha='right')
        ax.set_yticks(range(4),labels)
        ax.set_title(title,fontsize=12)
        for i in range(4):
            for j in range(4):
                value=matrix[i,j]
                ax.text(j,i,'—' if np.isnan(value) else f'{value:.2f}',ha='center',va='center',
                        color='white' if (not is_auc and abs(value)>.55) or (is_auc and value<.5) else 'black')
        fig.colorbar(im,ax=ax,fraction=.045,pad=.03)
        if is_auc:
            ax.set(ylabel='Train session',xlabel='Evaluate session')
    fig.suptitle('Outcome directions across sessions · Same 128D embedding space',fontsize=18)
    fig.text(.03,.025,'Cosines use coefficients converted back to common embedding coordinates. Common ridge alpha = 0.001.\n'
             'Transfer uses no target fitting; diagonal AUC omitted because final local fits are in-sample.',fontsize=10)
    fig.tight_layout(rect=(0,.12,1,.93))
    fig.savefig(output/'outcome_direction_comparison.png',dpi=180)
    plt.close(fig)
