"""Functional response ordering and independent-trial reproducibility checks."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree, leaves_list
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, silhouette_score


def summarize(cfg, output):
    units = pd.read_csv(output/'units.csv')
    scores = pd.read_csv(output/'neuron_response_scores.csv')
    with np.load(output/'cache/response_features.npz') as saved:
        features, halves, names = saved['features'], saved['halves'], saved['feature_names']
    eligible = scores.groupby(['recording_id', 'source_unit_row']).eligible.all()
    keep = eligible.reindex(pd.MultiIndex.from_frame(units[['recording_id', 'source_unit_row']])).to_numpy()
    keep &= np.isfinite(features).all(axis=1) & np.isfinite(halves).all(axis=(0, 1, 3))
    frame = units.loc[keep].copy().reset_index(drop=True)
    x, h = features[keep], halves[:, :, keep]
    if len(frame) < 20:
        raise ValueError('Too few supported, nonconstant response profiles')
    mean, scale = x.mean(axis=0), x.std(axis=0)
    if (scale < 1e-10).any():
        raise ValueError('Constant response feature')
    z = (x-mean)/scale
    tree = linkage(z, method='ward', optimal_ordering=True)
    order = leaves_list(tree)
    raw = cut_tree(tree, n_clusters=[cfg.display_clusters]).ravel()
    remap = {value: i+1 for i, value in enumerate(pd.unique(raw[order]))}
    frame['response_group'] = [remap[value] for value in raw]
    frame['ward_order'] = np.argsort(order)
    for i, name in enumerate(names):
        frame[name] = x[:, i]
        frame[name+'_z'] = z[:, i]
    frame.to_csv(output/'functional_response_groups.csv', index=False)
    pd.DataFrame(tree, columns=['left', 'right', 'height', 'size']).to_csv(output/'response_linkage.csv', index=False)
    reliability, stability = [], []
    counts = list(map(int, cfg.cluster_counts))
    for repeat in range(cfg.split_repeats):
        for subset, mask in [('all', np.ones(len(frame), bool)), ('sua', frame.decoder_label.eq('sua').to_numpy())]:
            for feature, a, b in zip(names, h[repeat, 0, mask].T, h[repeat, 1, mask].T):
                reliability.append(dict(repeat=repeat, subset=subset, feature=feature, neurons=mask.sum(),
                                        spearman_rho=spearmanr(a, b).statistic))
            for profile, columns in [('joint', list(range(10))), ('outcome_side', [2, 3, 4, 7, 8, 9]),
                                      ('side_only', [3, 4, 8, 9]), ('rpe_only', [0, 1, 5, 6])]:
                trees = [linkage(((h[repeat, half, mask]-mean)/scale)[:, columns], method='ward') for half in [0, 1]]
                labels = [cut_tree(t, n_clusters=counts) for t in trees]
                for col, count in enumerate(counts):
                    stability.append(dict(repeat=repeat, subset=subset, profile=profile, clusters=count,
                                          adjusted_rand=adjusted_rand_score(labels[0][:, col], labels[1][:, col])))
    reliability, stability = pd.DataFrame(reliability), pd.DataFrame(stability)
    reliability.to_csv(output/'feature_split_reliability.csv', index=False)
    stability.to_csv(output/'clustering_split_stability.csv', index=False)
    rng = np.random.default_rng(cfg.seed)
    sample = rng.choice(len(frame), min(cfg.silhouette_neurons, len(frame)), replace=False)
    silhouettes = []
    for repetition in range(-1, cfg.gaussian_references):
        # A covariance-matched Gaussian is a continuous reference, not a formal null test.
        values = z if repetition == -1 else rng.multivariate_normal(np.zeros(z.shape[1]), np.cov(z.T), len(z))
        current = tree if repetition == -1 else linkage(values, method='ward')
        labels = cut_tree(current, n_clusters=counts)
        distances = squareform(pdist(values[sample]))
        for col, count in enumerate(counts):
            silhouettes.append(dict(reference='observed' if repetition == -1 else 'gaussian',
                                    repeat=repetition, clusters=count,
                                    silhouette=silhouette_score(distances, labels[sample, col], metric='precomputed')))
    pd.DataFrame(silhouettes).to_csv(output/'clustering_continuous_reference.csv', index=False)
    summaries = []
    joined = scores.merge(units[['recording_id', 'source_unit_row', 'decoder_label', 'ccf_acronym']],
                          on=['recording_id', 'source_unit_row'], validate='many_to_one')
    for (window, sorting), group in joined.groupby(['window', 'decoder_label']):
        for metric in ['rpe_gain_cv_r2', 'signed_gain_cv_r2', 'choice_gain_cv_r2', 'interaction_gain_cv_r2', 'outcome_gain_cv_r2']:
            values = group.loc[group.eligible, metric].dropna()
            summaries.append(dict(window=window, sorting=sorting, metric=metric, units=len(values),
                                  median=values.median(), mean=values.mean(), fraction_positive=(values > 0).mean()))
    pd.DataFrame(summaries).to_csv(output/'prediction_gain_summary.csv', index=False)
    print(f'Total units: {len(units)}; complete supported profiles: {len(frame)}; region counts: {units.ccf_acronym.value_counts().to_dict()}', flush=True)
    print('Feature reliability, mean across block splits:\n'+reliability.groupby(['subset', 'feature']).spearman_rho.mean().to_string(), flush=True)
    print('Four-group reproducibility:\n'+stability.loc[stability.clusters.eq(4)].groupby(['subset', 'profile']).adjusted_rand.agg(['mean', 'min', 'max']).to_string(), flush=True)
