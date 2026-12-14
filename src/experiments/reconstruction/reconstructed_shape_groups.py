"""Descriptive clusters of reconstructed, trial-averaged response shapes."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.experiments.reconstruction.stretch_neighbor_comparison import normalize


def balanced_weights(frame):
    windows = frame.groupby('neuron_index').size()
    weights = 1/frame.neuron_index.map(windows).to_numpy()
    return weights/weights.sum()


def average_by_neuron(frame, arrays):
    """Each neuron contributes once per group, regardless of overlapping windows."""
    key = pd.MultiIndex.from_frame(frame[['group','neuron_index']])
    codes, levels = pd.factorize(key, sort=True)
    counts = np.bincount(codes)
    first = np.full(len(levels), len(frame), dtype=int)
    np.minimum.at(first, codes, np.arange(len(frame)))
    table = frame.iloc[first][['group','neuron_index','session','animal','unit_id','cell_type','region']].reset_index(drop=True)
    table['windows'] = counts
    table['neuron_window_fraction'] = counts/table.neuron_index.map(frame.groupby('neuron_index').size()).to_numpy()
    means = {}
    for name, values in arrays.items():
        sums = np.zeros((len(levels), values.shape[1]), np.float64)
        np.add.at(sums, codes, values)
        means[name] = sums/counts[:, None]
    return table, means


def run(cfg):
    source, output = Path(cfg.input), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'models').mkdir()
    OmegaConf.save(cfg, output/'config.yaml')
    frame = pd.read_csv(source/'candidate_windows.csv', dtype={'animal':str})
    with np.load(source/'cache/window_means.npz') as data:
        observed, predicted = data['observed_hz'], data['reconstructed_hz']
    if len(frame) != len(observed) or observed.shape != predicted.shape:
        raise ValueError('Candidate metadata and saved response arrays disagree')
    if not np.isfinite(predicted).all() or np.any(predicted.std(-1) < 1e-8):
        raise ValueError('Cannot cluster nonfinite or constant response shapes')
    features = normalize(predicted, center=True)
    weights = balanced_weights(frame)
    rng = np.random.default_rng(cfg.seed)
    sample = rng.choice(len(frame), min(cfg.silhouette_samples, len(frame)), replace=False, p=weights)
    total_variance = np.sum(weights[:, None]*(features-np.average(features,axis=0,weights=weights))**2)
    diagnostics, chosen = [], None
    for groups in sorted(set(list(cfg.sensitivity_groups)+[cfg.groups])):
        model = KMeans(n_clusters=groups, n_init=cfg.initializations, max_iter=300, random_state=cfg.seed)
        model.fit(features, sample_weight=weights)
        diagnostics.append(dict(groups=groups, weighted_squared_error=model.inertia_,
            variance_explained=1-model.inertia_/total_variance,
            sampled_silhouette=float(silhouette_score(features[sample],model.labels_[sample]))))
        if groups == cfg.groups:
            chosen = model
        print(f'{groups} groups: variance explained {diagnostics[-1]["variance_explained"]:.1%}; '
              f'silhouette {diagnostics[-1]["sampled_silhouette"]:.3f}', flush=True)
    # Display groups in increasing reconstructed peak time, not arbitrary fit-label order.
    order = np.argsort(chosen.cluster_centers_.argmax(1), kind='stable')
    relabel = np.empty(cfg.groups, dtype=int); relabel[order] = np.arange(1,cfg.groups+1)
    frame['group'] = relabel[chosen.labels_]
    centers = chosen.cluster_centers_[order]
    frame['centroid_cosine'] = np.sum(features*normalize(centers)[frame.group.to_numpy()-1], axis=1)
    frame['observed_reconstruction_shape_r'] = np.sum(normalize(observed,center=True)*features,axis=1)
    frame.to_csv(output/'window_groups.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(output/'group_count_diagnostics.csv', index=False)
    joblib.dump(dict(model=chosen,display_group_mapping=relabel,
                     definition='temporal-center then L2-normalize reconstructed 20-trial mean Hz response'),output/'models/shape_groups.joblib')
    dimension = observed.shape[1]
    arrays = dict(observed_hz=observed, reconstructed_hz=predicted,
                  observed_shape=normalize(observed,center=True)*np.sqrt(dimension),
                  reconstructed_shape=features*np.sqrt(dimension))
    units, means = average_by_neuron(frame, arrays)
    units.to_csv(output/'neuron_group_membership.csv', index=False)
    summaries, curves, composition = [], [], []
    times = -.5+(np.arange(dimension)+.5)*.1
    for group, indices in units.groupby('group').indices.items():
        selected = units.iloc[indices]
        observed_mean = means['observed_shape'][indices].mean(0)
        predicted_mean = means['reconstructed_shape'][indices].mean(0)
        summaries.append(dict(group=group, windows=int(selected.windows.sum()), neurons=len(selected),
            sessions=selected.session.nunique(), animals=selected.animal.nunique(),
            D1=int(selected.cell_type.eq('D1').sum()),D2=int(selected.cell_type.eq('D2').sum()),
            untagged=int(selected.cell_type.eq('Untagged').sum()),
            largest_session_fraction=selected.session.value_counts(normalize=True).max(),
            largest_animal_fraction=selected.animal.value_counts(normalize=True).max(),
            mean_observed_reconstructed_shape_r=float(normalize(observed_mean)@normalize(predicted_mean))))
        for field in ['all','session','animal','cell_type']:
            categories = {'All neurons':indices} if field == 'all' else {
                str(value): indices[rows] for value, rows in selected.groupby(field).indices.items()}
            for category, rows in categories.items():
                composition.append(dict(group=group,field=field,category=category,neurons=len(rows),
                    windows=int(units.iloc[rows].windows.sum()),fraction_of_group_neurons=len(rows)/len(indices)))
                for representation, values in means.items():
                    mean = values[rows].mean(0)
                    curves.append(pd.DataFrame(dict(group=group,field=field,category=category,neurons=len(rows),
                        representation=representation,time_s=times,mean=mean)))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'group_summary.csv',index=False)
    curves = pd.concat(curves,ignore_index=True)
    curves.to_csv(output/'group_average_curves.csv',index=False)
    composition = pd.DataFrame(composition)
    composition.to_csv(output/'group_composition.csv',index=False)
    from src.experiments.reconstruction.reconstructed_shape_group_plots import plot_results
    plot_results(cfg,summary,curves,composition,pd.DataFrame(diagnostics),output)
    (output/'methods.txt').write_text(
        'Input: same 72,972 eligible neuron × 20-original-trial stretches from the preceding neighbor comparison. '
        'Each response first averages 16–20 eligible trial responses in Hz, then is smoothed with Gaussian sigma100ms. '
        'All 11 sessions and CP/ACB neurons with eligible stretches retained; no retraining.\n'
        'Clustering uses ONLY original reconstructed response shapes: subtract each averaged curve’s temporal mean, then L2 normalize. '
        'Observed responses and metadata are not clustering features. K-means in 35D Euclidean space on unit-normalized curves; '
        'fit weights give equal total weight to each neuron, divided across its eligible windows. '
        'Sessions with more neurons contribute proportionally more weight; the four-neuron April 8 session is not upweighted to match larger sessions. '
        'No additional session/rate regression on reconstructed responses.\n'
        f'{cfg.groups} descriptive display groups; this is not an inferred number of biological types. '
        f'Alternative resolutions {list(cfg.sensitivity_groups)} assessed by weighted distortion and silhouette on a fixed balanced sample. '
        'Group IDs ordered by reconstructed centroid peak time.\n'
        'Neuron-group response averages: first average all assigned window curves for each neuron, then average neurons equally. '
        'Shape plots normalize each already-trial-averaged curve before these group averages. Hz plots preserve rates. '
        'Metadata curves use the same equal-neuron aggregation within each category; omit categories with fewer than '
        f'{cfg.minimum_neurons_per_curve} neurons. Metadata composition counts distinct neurons within each group.\n'
        'A neuron can contribute to several groups; these are response-state groups, not mutually exclusive neuron classes. '
        'Overlapping windows are retained but their number does not multiply a neuron’s weight within a group. '
        'Counts and curves are descriptive; no independent-trial confidence intervals or causal interpretation. '
        'All recordings were used to train reconstruction; observed comparisons are not held-out validation.\n')
    print(summary.to_string(index=False),flush=True)
    print(f'Saved {output}',flush=True)
