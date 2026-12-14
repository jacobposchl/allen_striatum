"""Anatomical readouts and response interpretation of fixed outcome latents."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.io import require_compute
from src.experiments.reconstruction.latent_maps import assemble_latents


def load_representations(source):
    checkpoint = torch.load(source / 'checkpoint_best.pt', map_location='cpu', weights_only=False)
    directory = source / 'recordings' / checkpoint['recording']
    units = pd.read_csv(directory / 'units.csv')
    trials = pd.read_csv(directory / 'trials.csv')
    identities, _ = assemble_latents(source, checkpoint, trials, units)
    averaged = source / 'latent_maps/neuron_trial_averages'
    means = pd.read_csv(averaged / 'by_outcome_latents.csv').set_index(['outcome', 'unit_id'])
    columns = [c for c in means if c.startswith('latent_')]
    reward = means.loc['Reward'].loc[units.id, columns].to_numpy(float)
    omission = means.loc['Omission'].loc[units.id, columns].to_numpy(float)
    difference = reward - omission
    saved = pd.read_csv(averaged / 'reward_minus_omission/difference_vectors.csv').set_index('unit_id')
    np.testing.assert_allclose(difference, saved.loc[units.id, columns], atol=1e-7)
    weight = checkpoint['model']['decoder.4.weight'].numpy().astype(float)
    bias = checkpoint['model']['decoder.4.bias'].numpy().astype(float)
    decoded = difference @ weight.T
    np.testing.assert_allclose(decoded, (reward @ weight.T + bias) - (omission @ weight.T + bias), atol=1e-12)
    # Hidden directions orthogonal to every output weight cannot change the final response.
    _, singular, right = np.linalg.svd(weight, full_matrices=False)
    rank = int((singular > singular[0] * max(weight.shape) * np.finfo(float).eps).sum())
    null = difference - (difference @ right[:rank].T) @ right[:rank]
    np.testing.assert_allclose(null @ weight.T, 0, atol=1e-12)
    models = {'Outcome difference': difference, 'Outcome midpoint': (reward + omission) / 2,
              'Static neuron latent': identities.astype(float),
              'Midpoint + difference': np.concatenate(((reward + omission) / 2, difference), axis=1),
              'Decoded response difference': decoded, 'Decoder-null difference': null}
    if not all(np.isfinite(x).all() for x in models.values()):
        raise ValueError('Nonfinite latent inputs')
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as cached:
        config = checkpoint['config']['data']
        factor = round(config['response_bin_s'] / config['bin_size_s'])
        rates = cached['counts'].astype(float).reshape(len(trials), len(units), -1, factor).sum(-1) / config['response_bin_s']
        baseline, scale = cached['baseline_hz'].astype(float), cached['scale_hz'].astype(float)
    outcomes = trials.condition.str.endswith('_reward').to_numpy()
    observed_normalized = (rates - baseline[..., None]) / scale[None, :, None]
    observed = observed_normalized[outcomes].mean(0) - observed_normalized[~outcomes].mean(0)
    baseline_difference = baseline[outcomes].mean(0) - baseline[~outcomes].mean(0)
    raw_observed = rates[outcomes].mean(0) - rates[~outcomes].mean(0)
    raw_decoded = decoded * scale[:, None] + baseline_difference[:, None]
    np.testing.assert_allclose(raw_observed, observed * scale[:, None] + baseline_difference[:, None], atol=1e-12)
    time = config['response_start_s'] + (np.arange(decoded.shape[1]) + .5) * config['response_bin_s']
    return units, models, observed, raw_observed, raw_decoded, time, rank


def evaluate_readouts(models, units, axis, cfg, output):
    targets = units[['ccf_dv', 'ccf_ap', 'ccf_ml']].to_numpy(float)
    labels = units.ccf_acronym.eq('CP').to_numpy(int)
    groups = pd.MultiIndex.from_frame(units[['ccf_dv', 'ccf_ap', 'ccf_ml']]).factorize()[0]
    results, predictions = [], []
    for seed in cfg.seeds:
        folds = list(StratifiedGroupKFold(cfg.outer_folds, shuffle=True, random_state=seed).split(targets, labels, groups))
        for name, features in {**models, 'Region-only baseline': labels[:, None]}.items():
            predicted = np.full_like(targets, np.nan)
            probabilities = np.full(len(labels), np.nan)
            decisions = np.full(len(labels), -1)
            for fold, (train, test) in enumerate(folds):
                assert not set(groups[train]) & set(groups[test])
                if name == 'Region-only baseline':
                    for region in [0, 1]:
                        predicted[test[labels[test] == region]] = targets[train[labels[train] == region]].mean(0)
                    continue
                inner = list(StratifiedGroupKFold(cfg.inner_folds, shuffle=True,
                    random_state=100 + seed + fold).split(features[train], labels[train], groups[train]))
                for a, b in inner:
                    assert not set(groups[train][a]) & set(groups[train][b])
                    assert len(np.unique(labels[train][a])) == len(np.unique(labels[train][b])) == 2
                regression = GridSearchCV(make_pipeline(StandardScaler(with_std=False), Ridge()),
                    {'ridge__alpha': list(cfg.penalties)}, cv=inner, scoring='r2', n_jobs=1)
                regression.fit(features[train], targets[train])
                predicted[test] = regression.predict(features[test])
                classifier = GridSearchCV(make_pipeline(StandardScaler(with_std=False),
                    LogisticRegression(max_iter=3000, class_weight='balanced')),
                    {'logisticregression__C': list(cfg.penalties)}, cv=inner, scoring='balanced_accuracy', n_jobs=1)
                classifier.fit(features[train], labels[train])
                probabilities[test] = classifier.predict_proba(features[test])[:, 1]
                decisions[test] = classifier.predict(features[test])
            assert np.isfinite(predicted).all()
            row = dict(representation=name, seed=seed,
                       probe_axis_r2=r2_score(targets @ axis, predicted @ axis))
            for index, coord in enumerate(['DV', 'AP', 'ML']):
                row[coord + '_r2'] = r2_score(targets[:, index], predicted[:, index])
            if name != 'Region-only baseline':
                assert np.isfinite(probabilities).all() and (decisions >= 0).all()
                row.update(balanced_accuracy=balanced_accuracy_score(labels, decisions), auc=roc_auc_score(labels, probabilities))
            results.append(row)
            predictions.append(pd.DataFrame(dict(unit_id=units.id, representation=name, seed=seed,
                predicted_dv=predicted[:, 0], predicted_ap=predicted[:, 1], predicted_ml=predicted[:, 2], cp_probability=probabilities)))
            print(f'{name}, seed {seed}: axis R²={row["probe_axis_r2"]:.3f}, balanced accuracy={row.get("balanced_accuracy", np.nan):.3f}', flush=True)
    scores = pd.DataFrame(results)
    scores.to_csv(output / 'cross_validation_scores.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / 'held_out_predictions.csv', index=False)
    summary = scores.groupby('representation', sort=False).mean(numeric_only=True).drop(columns='seed')
    summary.to_csv(output / 'prediction_summary.csv')
    return summary


def plot_results(units, models, observed, time, position, summary, output, cfg):
    names = list(models)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    short = ['Difference', 'Midpoint', 'Static', 'Midpoint + Δ', 'Decoded Δ', 'Decoder-null Δ']
    for offset, metric, label in [(-.25, 'DV_r2', 'DV'), (0, 'AP_r2', 'AP'), (.25, 'ML_r2', 'ML')]:
        axes[0].bar(np.arange(len(names)) + offset, summary.loc[names, metric], .25, label=label)
    axes[0].set(ylabel='Held-out R²', xticks=np.arange(len(names)), xticklabels=short, title='Predicting anatomical coordinates')
    axes[0].legend()
    axes[1].bar(np.arange(len(names)), 100 * summary.loc[names, 'balanced_accuracy'], color='#344e66')
    axes[1].axhline(50, color='gray', ls='--', label='Chance')
    axes[1].set(ylabel='Balanced accuracy (%)', ylim=(0, 100), xticks=np.arange(len(names)), xticklabels=short,
                title='Predicting CP versus ACB')
    for ax in axes:
        ax.tick_params(axis='x', rotation=25)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output / 'anatomical_prediction.png', dpi=cfg.plot_dpi)
    plt.close(fig)

    decoded = models['Decoded response difference']
    order = np.argsort(position)
    limit = max(np.abs(decoded).max(), np.abs(observed).max())
    fig, axes = plt.subplots(1, 3, figsize=(14, 6), gridspec_kw={'width_ratios': [1, 3, 3]}, layout='constrained')
    colors = np.where(units.ccf_acronym.eq('CP'), '#c99712', '#344e66')
    axes[0].scatter(position[order], np.arange(len(units)), c=colors[order], s=18)
    axes[0].set(xlabel='Position along CCF axis (µm)', ylabel='Neuron, sorted along probe', title='CP gold · ACB blue', ylim=(len(units)-.5, -.5))
    for ax, values, title in zip(axes[1:], [decoded, observed], ['Reconstructed reward − omission', 'Observed reward − omission']):
        im = ax.imshow(values[order], aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit,
                       extent=(time[0]-.05, time[-1]+.05, len(units)-.5, -.5))
        ax.axvline(0, color='black', lw=.6)
        ax.set(xlabel='Time from bout onset (s)', title=title)
    fig.colorbar(im, ax=axes[1:], label='Baseline-relative difference / neuron scale', shrink=.8)
    fig.savefig(output / 'responses_along_probe.png', dpi=cfg.plot_dpi)
    plt.close(fig)

    distances = squareform(pdist(models['Outcome difference']))
    sites = units[['ccf_dv', 'ccf_ap', 'ccf_ml']].to_numpy()
    eligible = np.any(sites[:, None] != sites[None], axis=-1)
    nearest = np.where(eligible, distances, np.inf).argmin(axis=1)
    anchors = [order[round(q*(len(order)-1))] for q in [.2, .5, .8]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout='constrained')
    for ax, anchor in zip(axes, anchors):
        neighbor = nearest[anchor]
        for index, color in [(anchor, '#0072b2'), (neighbor, '#d55e00')]:
            ax.plot(time, decoded[index], color=color, label=f'Neuron {units.id.iloc[index]} ({units.ccf_acronym.iloc[index]})')
            ax.plot(time, observed[index], color=color, ls='--', alpha=.55)
        ax.axhline(0, color='gray', lw=.7)
        ax.axvline(0, color='gray', lw=.7)
        ax.set(xlabel='Time from bout onset (s)', ylabel='Normalized reward − omission',
               title=f'Nearest latent neighbor · axis gap {abs(position[anchor]-position[neighbor]):.0f} µm')
        ax.legend(fontsize=9)
    fig.suptitle('Anchors at 20%, 50%, 80% of probe order · neighbors exclude the same CCF site\nSolid: reconstructed; dashed: observed. Selection uses latent distance, not response similarity.')
    fig.savefig(output / 'neighbor_response_examples.png', dpi=cfg.plot_dpi)
    plt.close(fig)
    frame = pd.DataFrame(dict(unit_id=units.id, neighbor_id=units.id.to_numpy()[nearest],
        axis_gap_um=np.abs(position-position[nearest]), latent_distance=distances[np.arange(len(units)), nearest],
        decoded_response_distance=np.linalg.norm(decoded-decoded[nearest], axis=1),
        observed_response_distance=np.linalg.norm(observed-observed[nearest], axis=1)))
    frame.to_csv(output / 'latent_neighbors.csv', index=False)
    return eligible, nearest


def evaluate_within_region(models, units, axis, cfg, output):
    """Measure improvement over known-region means, with all centering fit inside CV."""
    targets = units[['ccf_dv', 'ccf_ap', 'ccf_ml']].to_numpy(float)
    labels = units.ccf_acronym.eq('CP').to_numpy(int)
    groups = pd.MultiIndex.from_frame(units[['ccf_dv', 'ccf_ap', 'ccf_ml']]).factorize()[0]
    rows = []
    for seed in cfg.seeds:
        folds = list(StratifiedGroupKFold(cfg.outer_folds, shuffle=True, random_state=seed).split(targets, labels, groups))
        for name in ['Outcome difference', 'Outcome midpoint', 'Static neuron latent', 'Decoded response difference']:
            features = models[name]

            def predict(train, test, alpha):
                xmean = np.stack([features[train[labels[train] == region]].mean(0) for region in [0, 1]])
                ymean = np.stack([targets[train[labels[train] == region]].mean(0) for region in [0, 1]])
                ridge = Ridge(alpha=alpha).fit(features[train] - xmean[labels[train]], targets[train] - ymean[labels[train]])
                baseline = ymean[labels[test]]
                return baseline + ridge.predict(features[test] - xmean[labels[test]]), baseline

            prediction, baseline = np.empty_like(targets), np.empty_like(targets)
            for fold, (train, test) in enumerate(folds):
                inner = list(StratifiedGroupKFold(cfg.inner_folds, shuffle=True,
                    random_state=100 + seed + fold).split(features[train], labels[train], groups[train]))
                scores = [np.mean([r2_score(targets[train[b]], predict(train[a], train[b], alpha)[0])
                                   for a, b in inner]) for alpha in cfg.penalties]
                alpha = cfg.penalties[int(np.argmax(scores))]
                prediction[test], baseline[test] = predict(train, test, alpha)
            row = dict(representation=name, seed=seed)
            for index, coordinate in enumerate(['DV', 'AP', 'ML']):
                row[coordinate + '_incremental_r2'] = 1 - np.sum((targets[:, index] - prediction[:, index])**2) / np.sum((targets[:, index] - baseline[:, index])**2)
            row['probe_axis_incremental_r2'] = 1 - np.sum(((targets - prediction) @ axis)**2) / np.sum(((targets - baseline) @ axis)**2)
            rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(output / 'within_region_scores.csv', index=False)
    summary = results.groupby('representation', sort=False).mean(numeric_only=True).drop(columns='seed')
    summary.to_csv(output / 'within_region_summary.csv')
    return summary


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    torch.set_num_threads(cfg.cpu_threads)
    units, models, observed, raw_observed, raw_decoded, time, rank = load_representations(source)
    xyz = units[['ccf_dv', 'ccf_ap', 'ccf_ml']].to_numpy(float)
    if not np.isfinite(xyz).all():
        raise ValueError('Missing anatomical coordinates')
    anatomy = PCA().fit(xyz)
    axis = anatomy.components_[0] * np.sign(anatomy.components_[0, 0])
    position = xyz @ axis
    position -= position.min()
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    summary = evaluate_readouts(models, units, axis, cfg, output)
    within_region = evaluate_within_region(models, units, axis, cfg, output)
    eligible, nearest = plot_results(units, models, observed, time, position, summary, output, cfg)
    distance_arrays = {'latent': squareform(pdist(models['Outcome difference'])),
                       'decoded': squareform(pdist(models['Decoded response difference'])),
                       'observed': squareform(pdist(observed)),
                       'probe_axis': np.abs(position[:, None] - position[None])}
    metrics = {'ccf_axis_fraction_raw_um': anatomy.explained_variance_ratio_[0],
               'ccf_axis_fraction_standardized': PCA().fit(StandardScaler().fit_transform(xyz)).explained_variance_ratio_[0],
               'axis_depth_pearson': np.corrcoef(position, units.depth)[0, 1], 'decoder_rank': rank,
               'median_neuron_response_shape_correlation': np.median([np.corrcoef(a, b)[0, 1]
                    for a, b in zip(models['Decoded response difference'], observed)])}
    upper = np.triu(eligible, k=1)
    for name in ['decoded', 'observed', 'probe_axis']:
        distances = distance_arrays[name]
        metrics[f'latent_{name}_distance_spearman'] = spearmanr(distance_arrays['latent'][upper], distances[upper]).statistic
        metrics[f'neighbor_mean_{name}_distance'] = distances[np.arange(len(units)), nearest].mean()
        metrics[f'random_other_site_mean_{name}_distance'] = np.mean([distances[i, eligible[i]].mean() for i in range(len(units))])
    pd.Series(metrics, name='value').rename_axis('metric').to_csv(output / 'geometry_summary.csv')
    meta = units[['id', 'ccf_acronym', 'ccf_dv', 'ccf_ap', 'ccf_ml', 'depth', 'tip_site_rank']].copy()
    meta['ccf_axis_um'] = position
    meta.to_csv(output / 'probe_coordinates.csv', index=False)
    response_rows = []
    for name, values in [('decoded_normalized', models['Decoded response difference']), ('observed_normalized', observed),
                         ('decoded_hz', raw_decoded), ('observed_hz', raw_observed)]:
        response_rows.append(pd.DataFrame(dict(unit_id=np.repeat(units.id, len(time)), response=name,
            time_s=np.tile(time, len(units)), reward_minus_omission=values.ravel())))
    pd.concat(response_rows).to_csv(output / 'response_differences.csv', index=False)
    methods = ('Fixed epoch-93 reconstruction latents; all 523 trials (249 reward, 274 omission), 81 neurons. '
        'Outcome midpoint = (reward mean + omission mean)/2. Difference = reward mean minus omission mean. '
        'Five repeats of five-fold outer CV; same CCF sites grouped, class stratified. Three-fold grouped inner CV tunes ridge alpha '
        'and balanced logistic C. Training-fold mean centering only; no feature variance scaling. Ridge tuning averages R² across DV/AP/ML. '
        'Probe-axis R² is computed from predicted CCF coordinates projected onto the first geometric CCF PC (in micrometers). '
        'The region-only baseline predicts each coordinate from its training-fold region mean; it is given the true region. '
        'Within-region models center both latents and coordinates within each region using training data inside every inner and outer fold. '
        'Incremental R² = 1 − SSE(known region + latent)/SSE(known region alone); negative values mean adding the latent hurts held-out prediction. '
        'Decoder-null vectors are projected orthogonally to the final decoder row space. '
        'Readouts hold out anatomy labels, not reconstruction training. These are within-recording associations, not independent-session validation. '
        'Decoded normalized difference = W × hidden difference; bias cancels. To obtain raw Hz differences, multiply by each neuron’s scale '
        'and add its observed reward-minus-omission baseline difference. Plots use normalized baseline-relative differences. '
        'Pairwise correlations and neighbor examples are descriptive, not significance tests. Neighbors exclude identical CCF sites. '
        'Outcome groups pool left/right choices and recording times at their observed frequencies; associations are not causal outcome effects.')
    figures = [('anatomical_prediction', 'Anatomical prediction'), ('responses_along_probe', 'Response differences along the probe'),
               ('neighbor_response_examples', 'Nearest-neighbor response examples')]
    html = '<!doctype html><meta charset="utf-8"><title>Outcome latents, anatomy, and response shape</title>'
    html += '<style>body{font:16px system-ui;max-width:1600px;margin:30px auto;padding:0 24px;line-height:1.6}img{width:100%}td,th{padding:8px;text-align:right}</style>'
    html += '<h1>Outcome latents, anatomy, and response shape</h1><p>' + methods + '</p>'
    html += ('<h2>Interpretation</h2><p>The outcome difference is somewhat better at CP/ACB classification than the midpoint or static latent, '
             'while the midpoint predicts continuous position about as well. Differences between these estimates are exploratory, not significance tests. '
             f'One geometric axis explains {metrics["ccf_axis_fraction_raw_um"]:.1%} of CCF-coordinate variance in micrometers. '
             'These coordinates largely trace one probe trajectory. '
             f'Knowing the region alone predicts {summary.loc["Region-only baseline", "probe_axis_r2"]:.1%} of probe-axis variance. '
             f'Adding outcome-difference latents predicts {within_region.loc["Outcome difference", "probe_axis_incremental_r2"]:.1%} of the remaining variance. '
             'This provides limited evidence for a continuous position code beyond the regional distinction.</p>'
             '<p>Latent neighbors generally have similar response contrasts, but can be far apart anatomically. '
             'The selected examples expose both cases. Interpretation uses the original 256D vectors, not distances or inverse coordinates in the 2D UMAP. '
             'Anatomy is also readable from decoder-null directions, so not every anatomically informative hidden direction changes the output response.</p>')
    html += summary.round(3).to_html() + '<h2>Geometry checks</h2>' + pd.Series(metrics).round(4).to_frame('value').to_html()
    html += '<h2>Additional prediction within known regions</h2>' + within_region.round(3).to_html()
    for name, title in figures:
        html += f'<h2>{title}</h2><a href="{name}.png"><img src="{name}.png" alt="{title}"></a>'
    (output / 'index.html').write_text(html)
    print(summary.round(4).to_string(), flush=True)
    print(within_region.round(4).to_string(), flush=True)
    print(pd.Series(metrics).round(5).to_string(), flush=True)
    print(f'Completed: {output / "index.html"}', flush=True)
