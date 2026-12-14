"""Amplitude-invariant response families and fixed-shape spike-noise controls."""
import hashlib
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.shared_temporal_data import collect_trials
from src.models.dunl_response import load_reference, make_model, predict


def normalize_shapes(rates):
    centered = rates-rates.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(centered, axis=-1)
    return centered/np.maximum(norm[:, None], 1e-12), norm


def infer(model, counts, units, background, batch_size):
    result = np.empty(counts.shape, np.float32)
    with torch.no_grad():
        for start in range(0, len(counts), batch_size):
            stop = min(start+batch_size, len(counts))
            y = torch.as_tensor(counts[start:stop, None], dtype=torch.float32, device=background.device)
            log_rate, _ = predict(model, y, torch.ones_like(y), background[units[start:stop]])
            result[start:stop] = log_rate.exp().cpu().numpy()[:, 0]
    return result


def balanced_rows(meta, split, limit, rng, valid):
    rows = []
    for _, group in meta[(meta.split == split) & valid].groupby('unit_index', sort=True):
        rows.extend(rng.choice(group.index, min(limit, len(group)), replace=False))
    return np.asarray(rows)


def assign(shapes, norm, totals, centers):
    distance = ((shapes[:, None]-centers[None])**2).sum(axis=-1)
    labels = distance.argmin(axis=1)
    labels[(norm < 1e-7) | (totals == 0)] = -1
    return labels


def occupancy(labels, unit, n_units, k):
    valid = labels >= 0
    counts = np.bincount(unit[valid]*k+labels[valid], minlength=n_units*k).reshape(n_units, k)
    return counts/np.maximum(counts.sum(axis=1, keepdims=True), 1), counts.sum(axis=1)


def repertoire(labels, unit, n_units, k):
    p, n = occupancy(labels, unit, n_units, k)
    entropy = -(p*np.log(np.maximum(p, 1e-12))).sum(axis=1)
    return p, n, p.max(axis=1), np.exp(entropy)


def adjacent_pairs(meta, window_duration):
    """Never join missing source trials, split boundaries, units, or overlapping windows."""
    same = (meta.unit_index.to_numpy()[1:] == meta.unit_index.to_numpy()[:-1])
    consecutive = np.diff(meta.source_trial_row) == 1
    same_split = meta.split.to_numpy()[1:] == meta.split.to_numpy()[:-1]
    nonoverlap = np.diff(meta.goCue_start_time) >= window_duration-1e-8
    left = np.flatnonzero(same & consecutive & same_split & nonoverlap)
    return left, left+1


def transition_matrix(labels, pairs, k):
    a, b = labels[pairs[0]], labels[pairs[1]]
    valid = (a >= 0) & (b >= 0)
    return np.bincount(a[valid]*k+b[valid], minlength=k*k).reshape(k, k)


def build_data(cfg, source_cfg, model, background, fingerprint):
    cache = resolve(cfg.cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/'reconstructions.npz'
    if path.exists():
        data = np.load(path)
        if str(data['fingerprint']) == fingerprint:
            print('Loading verified reconstruction cache.', flush=True)
            return (data['counts'], data['rates'], pd.read_csv(cache/'trials.csv'),
                    pd.read_csv(cache/'units.csv'), data['times'])
    sessions, units, _, edges = collect_trials(source_cfg)
    original = pd.read_csv(resolve(source_cfg.output)/'units.csv')
    np.testing.assert_array_equal(units.global_unit_id.astype(str), original.global_unit_id.astype(str))
    counts, tables = [], []
    for session in sessions:
        for local, unit in enumerate(session['indices']):
            counts.append(session['counts'][local])
            table = session['trials'][['source_trial_row', 'goCue_start_time']].copy()
            table['unit_index'] = unit
            table['split'] = session['split']
            tables.append(table)
    counts = np.concatenate(counts)
    meta = pd.concat(tables, ignore_index=True)
    print(f'Reconstructing {len(counts):,} neuron-trials.', flush=True)
    rates = infer(model, counts, meta.unit_index.to_numpy(), background, cfg.batch_size)
    times = (edges[:-1]+edges[1:])/2
    np.savez_compressed(path, counts=counts, rates=rates, times=times, fingerprint=fingerprint)
    meta.to_csv(cache/'trials.csv', index=False)
    units.to_csv(cache/'units.csv', index=False)
    return counts, rates, meta, units, times


def neuron_groups(train_p, test_p, cfg, rng, output):
    """Exploratory grouping; matched Gaussian reference is a geometry diagnostic."""
    x, heldout = np.sqrt(train_p), np.sqrt(test_p)
    rows, models = [], []
    for k in cfg.neuron_group_counts:
        model = KMeans(n_clusters=k, n_init=20, random_state=cfg.seed).fit(x)
        labels = model.predict(heldout)
        rows.append(dict(groups=k, train_silhouette=silhouette_score(x, model.labels_),
                         test_silhouette=silhouette_score(heldout, labels)))
        models.append(model)
    table = pd.DataFrame(rows)
    best = int(table.train_silhouette.argmax())
    model = models[best]
    # Apply the same K search to each covariance-matched, unimodal reference sample.
    covariance = np.cov(x.T)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    transform = vectors*np.sqrt(np.maximum(eigenvalues, 0))
    null = []
    for rep in range(cfg.gaussian_repeats):
        sample = rng.normal(size=x.shape)@transform.T+x.mean(axis=0)
        scores = []
        for k in cfg.neuron_group_counts:
            fitted = KMeans(n_clusters=k, n_init=10, random_state=rep).fit(sample)
            scores.append(silhouette_score(sample, fitted.labels_))
        null.append(max(scores))
    table.to_csv(output/'neuron_group_selection.csv', index=False)
    pd.DataFrame({'max_silhouette': null}).to_csv(output/'neuron_group_gaussian_reference.csv', index=False)
    return model.predict(heldout), dict(neuron_groups=int(model.n_clusters),
        neuron_group_train_silhouette=float(table.iloc[best].train_silhouette),
        neuron_group_test_silhouette=float(table.iloc[best].test_silhouette),
        neuron_group_train_test_agreement=float(np.mean(model.predict(x) == model.predict(heldout))),
        train_test_shape_preference_correlation=float(np.corrcoef(train_p[:, 0], test_p[:, 0])[0, 1]),
        gaussian_reference_95=float(np.quantile(null, .95)))



def preference_distribution(successes, totals, cfg, output):
    """Compare a continuous beta preference distribution with a two-component mixture.

    Beta-binomial observations account for finite trial counts. Cross-validation holds
    out neurons distributed across the existing recordings, not entire animals.
    """
    from scipy.optimize import minimize
    from scipy.special import betaln, expit, logsumexp
    from sklearn.model_selection import KFold
    successes, totals = np.asarray(successes), np.asarray(totals)
    def log_probability(parameters, y, n, components):
        # The omitted binomial coefficient is identical across the compared models.
        alpha, beta = np.exp(parameters[:2*components].reshape(components, 2)).T
        terms = betaln(y[:, None]+alpha, n[:, None]-y[:, None]+beta)-betaln(alpha, beta)
        if components == 1:
            return terms[:, 0]
        weight = expit(parameters[-1])
        return logsumexp(terms+np.log([weight, 1-weight]), axis=1)
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for fold, (training, heldout) in enumerate(KFold(5, shuffle=True, random_state=cfg.seed).split(totals)):
        for components in [1, 2]:
            best = None
            for _ in range(8):
                initial = rng.normal(.7, .8, 2*components+(components == 2))
                fitted = minimize(lambda pars: -log_probability(pars, successes[training], totals[training], components).mean(),
                                  initial, method='L-BFGS-B', bounds=[(-4, 8)]*(2*components)+([(-5, 5)] if components == 2 else []))
                if fitted.success and (best is None or fitted.fun < best.fun):
                    best = fitted
            if best is None:
                raise RuntimeError('Preference-distribution fitting did not converge')
            rows.append(dict(fold=fold, components=components, neurons=len(heldout),
                heldout_mean_log_likelihood=log_probability(best.x, successes[heldout], totals[heldout], components).mean()))
    result = pd.DataFrame(rows)
    result.to_csv(output/'preference_distribution_cv.csv', index=False)
    wide = result.pivot(index='fold', columns='components', values='heldout_mean_log_likelihood')
    return dict(two_group_vs_continuous_preference_gain_nats_per_neuron=float((wide[2]-wide[1]).mean()),
                folds_favoring_two_preference_groups=int(np.sum(wide[2] > wide[1])))


def run(cfg):
    require_compute()
    torch.set_num_threads(2)
    rng = np.random.default_rng(cfg.seed)
    source, output = resolve(cfg.source), resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    model_cfg = OmegaConf.load(source/'config.yaml')
    source_cfg = model_cfg.resolved.source_config
    if OmegaConf.to_container(source_cfg.unit_filters) != load_unit_filters():
        raise ValueError('DUNL cohort does not match the current shared filters')
    cfg.unit_filters = source_cfg.unit_filters
    cfg.resolved = dict(normalization='subtract trial temporal mean then divide by L2 norm; retain cue alignment',
        unresolved='zero spike count or numerically flat reconstruction; no unit rate exclusion',
        shape_selection='maximum validation silhouette; equal neuron sampling; train fits only',
        test_use='all-bin reconstruction on DUNL-held-out trials; not a new prediction benchmark',
        fixed_shape_null='multinomial time bins with observed trial spike total and test-neuron mean PSTH smoothed 100 ms; frozen DUNL inference background unchanged',
        transition_selection='test only; consecutive source trial rows; nonoverlapping 5.5 s response windows',
        neuron_groups='exploratory K-means of square-root shape occupancies; train selected, test evaluated',
        preference_distribution='Five-fold held-out-neuron beta-binomial log likelihood: one continuous beta preference distribution versus two-component beta mixture; eight fitting starts')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(source/'model.pt', weights_only=True, map_location=device)
    reference = load_reference(resolve(model_cfg.reference_root)/'model.py', model_cfg.reference_sha256)
    model = make_model(reference, **checkpoint['spec'], cfg=model_cfg, device=device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    background = checkpoint['background'].to(device)
    source_files = [(str(p), p.stat().st_size, p.stat().st_mtime_ns)
                    for p in sorted(resolve(source_cfg.recording_root).glob('*.h5'))]
    fingerprint = hashlib.sha256((hashlib.sha256((source/'model.pt').read_bytes()).hexdigest()+
        OmegaConf.to_yaml(source_cfg)+str(source_files)).encode()).hexdigest()
    cfg.resolved.source_fingerprint = fingerprint
    counts, rates, meta, units, times = build_data(cfg, source_cfg, model, background, fingerprint)
    unit = meta.unit_index.to_numpy()
    n_units = len(units)
    totals = counts.sum(axis=1)
    shapes, norm = normalize_shapes(rates)
    valid = (totals > 0) & (norm >= 1e-7)
    fit = balanced_rows(meta, 'train', cfg.fit_trials_per_unit, rng, valid)
    validation = balanced_rows(meta, 'validation', cfg.validation_trials_per_unit, rng, valid)
    print(f'Clustering {len(fit):,} balanced training shapes; {len(validation):,} validation shapes.', flush=True)
    candidates, scores = [], []
    for k in cfg.shape_counts:
        clustering = MiniBatchKMeans(n_clusters=k, batch_size=2048, n_init=10, max_iter=200,
                                    random_state=cfg.seed).fit(shapes[fit])
        labels = clustering.predict(shapes[validation])
        score = silhouette_score(shapes[validation], labels)
        scores.append(dict(shapes=k, validation_silhouette=score,
                           validation_distortion=np.min(clustering.transform(shapes[validation])**2, axis=1).mean()))
        candidates.append(clustering.cluster_centers_)
    selection = pd.DataFrame(scores)
    selection.to_csv(output/'shape_selection.csv', index=False)
    centers = candidates[int(selection.validation_silhouette.argmax())]
    # Display families ordered by their largest signed deviation's time.
    centers = centers[np.argsort(np.argmax(np.abs(centers), axis=1))]
    k = len(centers)
    labels = assign(shapes, norm, totals, centers)
    meta['shape'] = labels+1
    meta['spike_count'] = totals
    meta['shape_distance'] = np.where(labels >= 0, np.linalg.norm(shapes-centers[np.maximum(labels, 0)], axis=1), np.nan)
    meta.to_csv(output/'trial_shapes.csv', index=False)
    pd.DataFrame(centers.T*np.sqrt(len(times)), index=times,
                 columns=[f'shape_{i+1}' for i in range(k)]).rename_axis('time_s').to_csv(output/'shape_centers.csv')
    test_rows = np.flatnonzero(meta.split == 'test')
    test_meta = meta.iloc[test_rows].reset_index(drop=True)
    test_unit, test_labels = unit[test_rows], labels[test_rows]
    test_p, test_n, dominance, effective = repertoire(test_labels, test_unit, n_units, k)
    train_rows = np.flatnonzero(meta.split == 'train')
    train_p, _ = occupancy(labels[train_rows], unit[train_rows], n_units, k)
    groups, group_summary = neuron_groups(train_p, test_p, cfg, rng, output)
    if k == 2:
        group_summary.update(preference_distribution(np.rint(test_p[:, 1]*test_n), test_n, cfg, output))
    pairs = adjacent_pairs(test_meta, float(source_cfg.window_s[1]-source_cfg.window_s[0]))
    matrix = transition_matrix(test_labels, pairs, k)
    # Preserve each neuron's repertoire, while removing sequential dependence.
    unit_rows = [np.flatnonzero(test_unit == i) for i in range(n_units)]
    shuffled = []
    for _ in range(cfg.order_shuffles):
        permuted = test_labels.copy()
        for rows in unit_rows:
            permuted[rows] = rng.permutation(permuted[rows])
        shuffled.append(transition_matrix(permuted, pairs, k))
    shuffled = np.asarray(shuffled)
    expected = shuffled.mean(axis=0)
    print(f'Selected {k} shapes; validation silhouette={selection.validation_silhouette.max():.3f}. '
          f'Running {cfg.noise_repeats} fixed-shape spike-noise controls.', flush=True)
    # Match the test-period mean to avoid mistaking a train-to-test mean shift for switching.
    test_mean = np.stack([counts[test_rows[rows]].mean(axis=0) for rows in unit_rows])
    probabilities = np.maximum(gaussian_filter1d(test_mean, 2., axis=1), 1e-12)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    null_dominance, null_effective, null_matrices = [], [], []
    test_totals = totals[test_rows]
    for rep in range(cfg.noise_repeats):
        simulated = np.empty_like(counts[test_rows])
        for i, rows in enumerate(unit_rows):
            simulated[rows] = rng.multinomial(test_totals[rows].astype(int), probabilities[i].astype(float)/probabilities[i].sum(dtype=float))
        reconstruction = infer(model, simulated, test_unit, background, cfg.batch_size)
        simulated_shapes, simulated_norm = normalize_shapes(reconstruction)
        simulated_labels = assign(simulated_shapes, simulated_norm, test_totals, centers)
        _, _, dom, eff = repertoire(simulated_labels, test_unit, n_units, k)
        null_dominance.append(dom)
        null_effective.append(eff)
        null_matrices.append(transition_matrix(simulated_labels, pairs, k))
        if (rep+1) % 4 == 0:
            print(f'Fixed-shape controls: {rep+1}/{cfg.noise_repeats}', flush=True)
    null_dominance, null_effective, null_matrices = map(np.asarray, (null_dominance, null_effective, null_matrices))
    columns = ['unit_index', 'global_unit_id', 'animal', 'recording_file', 'id', 'label', 'ccf_acronym']
    table = units[columns].copy()
    table['test_trials'] = np.bincount(test_unit, minlength=n_units)
    table['assigned_trials'] = test_n
    table['dominant_shape'] = test_p.argmax(axis=1)+1
    table['dominant_fraction'] = dominance
    table['effective_shapes'] = effective
    table['neuron_group'] = groups+1
    table['fixed_shape_null_dominant_mean'] = null_dominance.mean(axis=0)
    table['fixed_shape_null_effective_mean'] = null_effective.mean(axis=0)
    table['fixed_shape_null_effective_975'] = np.quantile(null_effective, .975, axis=0)
    for i in range(k):
        table[f'shape_{i+1}_fraction'] = test_p[:, i]
    table.to_csv(output/'neuron_repertoires.csv', index=False)
    table.assign(excess_effective_shapes=effective-null_effective.mean(axis=0)).groupby('animal').agg(
        units=('unit_index', 'size'), mean_effective_shapes=('effective_shapes', 'mean'),
        fixed_shape_noise=('fixed_shape_null_effective_mean', 'mean'),
        excess_effective_shapes=('excess_effective_shapes', 'mean')).to_csv(output/'animal_summary.csv')
    for field in ['animal', 'recording_file', 'label']:
        pd.crosstab(table[field], table.neuron_group).to_csv(output/f'neuron_groups_by_{field}.csv')
    transition_rows = []
    for a in range(k):
        for b in range(k):
            transition_rows.append(dict(from_shape=a+1, to_shape=b+1, count=matrix[a, b],
                probability=matrix[a,b]/max(matrix[a].sum(), 1), shuffled_count=expected[a,b],
                enrichment=matrix[a,b]/max(expected[a,b], 1e-12),
                shuffle_lower=np.quantile(shuffled[:,a,b], .025), shuffle_upper=np.quantile(shuffled[:,a,b], .975)))
    pd.DataFrame(transition_rows).to_csv(output/'transitions.csv', index=False)
    null_stay = np.trace(null_matrices, axis1=1, axis2=2)/null_matrices.sum(axis=(1,2))
    shuffle_stay = np.trace(shuffled, axis1=1, axis2=2)/shuffled.sum(axis=(1,2))
    pd.DataFrame(dict(repeat=np.arange(cfg.noise_repeats), mean_dominant_fraction=null_dominance.mean(axis=1),
        mean_effective_shapes=null_effective.mean(axis=1), stay_probability=null_stay)).to_csv(output/'fixed_shape_null.csv', index=False)
    np.savez_compressed(resolve(cfg.cache)/'controls.npz', null_effective=null_effective,
        null_dominance=null_dominance, null_matrices=null_matrices, shuffled=shuffled)
    summary = dict(units=n_units, neuron_trials=len(meta), test_neuron_trials=len(test_rows), shapes=k,
        validation_silhouette=float(selection.validation_silhouette.max()),
        unresolved_test_fraction=float(np.mean(test_labels < 0)),
        median_dominant_fraction=float(np.median(dominance)),
        units_at_least_80pct_one_shape=int(np.sum(dominance >= .8)),
        mean_effective_shapes=float(effective.mean()),
        fixed_shape_null_mean_effective=float(null_effective.mean()),
        units_above_pointwise_noise_975=int(np.sum(effective > table.fixed_shape_null_effective_975)),
        eligible_transition_pairs=len(pairs[0]), assigned_transition_pairs=int(matrix.sum()),
        stay_probability=float(np.trace(matrix)/matrix.sum()), shuffled_stay_probability=float(shuffle_stay.mean()),
        fixed_shape_null_stay_probability=float(null_stay.mean()), **group_summary)
    cfg.resolved.summary = summary
    OmegaConf.save(cfg, output/'config.yaml')
    print(summary, flush=True)
    from src.experiments.responses.dunl_shape_states_plot import draw
    draw(output, times, centers, shapes[test_rows], test_labels, test_meta, table, matrix,
         expected, selection, null_effective, null_stay, shuffle_stay, train_p)
