"""Cluster aligned, consecutive-trial peak-state transitions with missing-data masks."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree, leaves_list
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score, adjusted_rand_score
from omegaconf import OmegaConf

from .bout_event_peak_timing import peak_timing
from .pooled_bout_peak_timing import pool_peak_times


STATE_NAMES = ['Before', 'Near', 'After']
CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']


def peak_states(latency, tolerance=.1):
    states = np.full(latency.shape, -1, dtype=np.int8)
    finite = np.isfinite(latency)
    states[finite & (latency < -tolerance - 1e-9)] = 0
    states[finite & (np.abs(latency) <= tolerance + 1e-9)] = 1
    states[finite & (latency > tolerance + 1e-9)] = 2
    return states


def transition_codes(states, adjacent):
    valid = (states[:, :-1] >= 0) & (states[:, 1:] >= 0) & adjacent[None, :, None]
    return np.where(valid, states[:, :-1] * 3 + states[:, 1:], -1)


def sequence_distance(codes, minimum_overlap):
    """Fraction of unequal directed transitions at the same trial pair; equal event weight."""
    distances = []
    supports = []
    for event in range(codes.shape[-1]):
        values = codes[..., event]
        valid = (values >= 0).astype(float)
        overlap = valid @ valid.T
        matched = np.zeros_like(overlap)
        for code in range(9):
            mask = (values == code).astype(float)
            matched += mask @ mask.T
        distance = np.ones_like(overlap)
        np.divide(matched, overlap, out=distance, where=overlap > 0)
        distance = 1 - distance
        distance[overlap < minimum_overlap] = 1
        np.fill_diagonal(distance, 0)
        distances.append(np.clip(distance, 0, 1))
        supports.append(overlap)
    result = np.mean(distances, axis=0)
    np.testing.assert_allclose(result, result.T)
    return result, np.stack(supports)


def fit_groups(distance, min_cluster_size=10, method='complete'):
    tree = linkage(squareform(distance, checks=False), method=method, optimal_ordering=True)
    records, candidates = [], {}
    for k in range(2, min(8, len(distance)-1) + 1):
        labels = cut_tree(tree, n_clusters=k).ravel()
        smallest = int(np.bincount(labels).min())
        score = silhouette_score(distance, labels, metric='precomputed')
        records.append(dict(clusters=k, silhouette=score, smallest_cluster=smallest,
                            eligible=smallest >= min_cluster_size))
        if smallest >= min_cluster_size:
            candidates[k] = (score, labels)
    if candidates:
        k = max(candidates, key=lambda value: candidates[value][0])
    else:
        # Retain an explicitly exploratory two-way cut if no balanced cut exists.
        k = 2
        labels = cut_tree(tree, n_clusters=k).ravel()
        candidates[k] = (silhouette_score(distance, labels, metric='precomputed'), labels)
    return candidates[k][1], candidates[k][0], pd.DataFrame(records), leaves_list(tree)


def run(config_path):
    from .peak_timing_transition_plot import plot_sequences, plot_transition_matrices
    cfg = OmegaConf.load(config_path)
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    trials = pd.read_csv(source / 'trials.csv')
    original = OmegaConf.load(source / 'config.yaml')
    units = pd.read_csv(Path(original.source) / 'units.csv').set_index('id')
    with np.load(source / 'cache/peak_timing.npz') as cache:
        rates, offsets, ids = cache['trial_rate_hz'], cache['offsets_s'], cache['unit_ids']
        events = cache['event_types'].tolist()
    units = units.loc[ids].copy()
    np.testing.assert_array_equal(rates.shape[:3], [len(trials), len(units), len(events)])
    assert trials.trial_index.is_monotonic_increasing and trials.trial_index.is_unique
    adjacent = np.diff(trials.trial_index) == 1
    latency, boundary = peak_timing(rates, offsets)
    states = peak_states(latency.transpose(1, 0, 2), cfg.near_threshold_s)
    codes = transition_codes(states, adjacent)
    coverage = (codes >= 0).sum(axis=1) / adjacent.sum()
    eligible = (coverage >= cfg.minimum_transition_coverage).all(axis=1)
    selected = np.flatnonzero(eligible)
    if len(selected) < 20:
        raise ValueError('Too few supported neurons for the requested clustering.')
    distance, overlap = sequence_distance(codes[selected], cfg.minimum_pair_overlap)
    labels, score, selection, leaf_order = fit_groups(distance, cfg.minimum_cluster_size)
    average_labels, average_score, _, _ = fit_groups(distance, cfg.minimum_cluster_size, method='average')
    # Number groups in the dendrogram display order.
    group_order = list(dict.fromkeys(labels[leaf_order]))
    mapping = {old: new for new, old in enumerate(group_order, start=1)}
    labels = np.array([mapping[value] for value in labels])
    display_order = selected[leaf_order]
    assignments = np.zeros(len(ids), dtype=int)
    assignments[selected] = labels
    units['cluster'] = assignments
    units['onset_transition_coverage'] = coverage[:, 0]
    units['offset_transition_coverage'] = coverage[:, 1]
    units['display_rank'] = 0
    units.loc[ids[display_order], 'display_rank'] = np.arange(1, len(selected)+1)
    units[['source_unit_row', 'ccf_acronym', 'label', 'cluster', 'display_rank',
           'onset_transition_coverage', 'offset_transition_coverage']].to_csv(output / 'neuron_clusters.csv')
    selection.to_csv(output / 'cluster_selection.csv', index=False)
    trials.to_csv(output / 'trial_key.csv', index=False)
    for e, event in enumerate(events):
        # Human-readable wide sequences retain undefined cells and trial-gap breaks.
        state_text = np.array(['B', 'N', 'A', '?'])[np.where(states[..., e] < 0, 3, states[..., e])]
        state_table = pd.DataFrame(state_text, index=pd.Index(ids, name='unit_id'), columns=trials.trial_index.astype(str))
        state_table.to_csv(output / f'{event}_state_sequences.csv')
        transition_names = np.array([f'{a}>{b}' for a in 'BNA' for b in 'BNA'] + ['?'])
        values = transition_names[np.where(codes[..., e] < 0, 9, codes[..., e])]
        values[:, ~adjacent] = 'GAP'
        columns = [f'{a}>{b}' for a,b in zip(trials.trial_index.iloc[:-1], trials.trial_index.iloc[1:])]
        pd.DataFrame(values, index=pd.Index(ids, name='unit_id'), columns=columns).to_csv(output / f'{event}_transition_sequences.csv')
    records = []
    for u, unit_id in enumerate(ids):
        for e, event in enumerate(events):
            count = np.bincount(codes[u, :, e][codes[u, :, e] >= 0], minlength=9).reshape(3,3)
            for a in range(3):
                total = count[a].sum()
                for b in range(3):
                    records.append(dict(unit_id=unit_id, cluster=assignments[u], event=event,
                                        from_state=STATE_NAMES[a], to_state=STATE_NAMES[b], count=count[a,b],
                                        probability=count[a,b]/total if total else np.nan))
    transition_table = pd.DataFrame(records)
    transition_table.to_csv(output / 'neuron_transition_probabilities.csv', index=False)
    condition_rows = []
    for group in sorted(np.unique(labels)):
        members = assignments == group
        for e, event in enumerate(events):
            for condition in CONDITIONS:
                subset = states[members][:, trials.condition.eq(condition).to_numpy(), e]
                for state, name in [(0,'Before'),(1,'Near'),(2,'After'),(-1,'Undefined')]:
                    condition_rows.append(dict(cluster=group,event=event,condition=condition,state=name,
                                               fraction=(subset == state).mean()))
    pd.DataFrame(condition_rows).to_csv(output / 'cluster_condition_state_fractions.csv', index=False)
    print(f'{len(selected)}/{len(ids)} neurons supported; {adjacent.sum()} consecutive pairs; '
          f'{len(group_order)} groups, silhouette={score:.4f}', flush=True)

    # Refit each independent circular shift: preserves each neuron's state/run pattern
    # and onset-offset relationship while disrupting common trial alignment.
    rng = np.random.default_rng(cfg.seed)
    null_scores = []
    for repeat in range(cfg.null_repeats):
        shifts = rng.integers(1, len(trials), size=len(selected))
        positions = (np.arange(len(trials))[None, :] - shifts[:, None]) % len(trials)
        shifted = states[selected][np.arange(len(selected))[:, None], positions]
        shuffled_codes = transition_codes(shifted, adjacent)
        shuffled_distance, _ = sequence_distance(shuffled_codes, cfg.minimum_pair_overlap)
        _, null_score, _, _ = fit_groups(shuffled_distance, cfg.minimum_cluster_size)
        null_scores.append(null_score)
        if (repeat + 1) % 25 == 0:
            print(f'Circular-shift checks: {repeat+1}/{cfg.null_repeats}', flush=True)
    p_value = (1 + sum(value >= score for value in null_scores)) / (1 + len(null_scores))
    pd.DataFrame({'repeat':np.arange(1,len(null_scores)+1), 'best_silhouette':null_scores}).to_csv(output/'circular_shift_scores.csv',index=False)

    # Smoothed comparison stays chronological and never spans a missing source trial.
    smooth_latency = np.full((len(ids),len(trials),len(events)),np.nan)
    breaks = np.r_[0, np.flatnonzero(~adjacent)+1, len(trials)]
    for first, stop in zip(breaks[:-1], breaks[1:]):
        smooth_latency[:, first:stop], _, _ = pool_peak_times(rates[first:stop],offsets,5,3)
    smooth_states = peak_states(smooth_latency,cfg.near_threshold_s)
    smooth_codes = transition_codes(smooth_states, adjacent)
    smooth_distance, _ = sequence_distance(smooth_codes[selected],cfg.minimum_pair_overlap)
    smooth_labels, smooth_score, _, _ = fit_groups(smooth_distance,cfg.minimum_cluster_size)
    ari = adjusted_rand_score(labels,smooth_labels)
    checks = []
    for name, current in [('single_trial',codes[selected]),('rolling_5trials',smooth_codes[selected])]:
        for e,event in enumerate(events):
            valid = current[...,e] >= 0
            self_transition = np.isin(current[...,e],[0,4,8])
            checks.append(dict(analysis=name,event=event,defined_pairs=int(valid.sum()),
                               self_transition_fraction=float(self_transition.sum()/valid.sum())))
    pd.DataFrame(checks).to_csv(output/'smoothing_comparison.csv',index=False)
    units['five_trial_comparison_cluster'] = 0
    units.loc[ids[selected],'five_trial_comparison_cluster'] = smooth_labels+1
    units[['cluster','five_trial_comparison_cluster']].to_csv(output/'cluster_smoothing_comparison.csv')
    # Quantify boundary-peak burden without interpreting an edge maximum as a local peak.
    edge_fraction = boundary[:, selected].sum()/np.isfinite(latency[:,selected]).sum()
    plot_sequences(output, trials, units, states, display_order, events, cfg.near_threshold_s)
    plot_transition_matrices(output,transition_table,events)
    report = (f'Neurons: {len(ids)} total; {len(selected)} clustered; {len(ids)-len(selected)} insufficient transition coverage.\n'
              f'Trials: {len(trials)} included, {adjacent.sum()} consecutive pairs, {sum(~adjacent)} source-trial gaps excluded.\n'
              f'Complete-linkage exploratory group sizes: {dict(zip(map(int,np.unique(labels)),map(int,np.unique(labels,return_counts=True)[1])))}.\n'
              f'Average-linkage comparison: sizes={np.bincount(average_labels).tolist()}, silhouette={average_score:.4f}.\n'
              f'Chosen silhouette: {score:.4f}; shifted mean {np.mean(null_scores):.4f}; '
              f'95th percentile {np.quantile(null_scores,.95):.4f}; empirical p={p_value:.4f}.\n'
              f'Five-trial comparison silhouette={smooth_score:.4f}, groups={len(np.unique(smooth_labels))}, '
              f'adjusted Rand agreement={ari:.4f}.\n'
              f'Boundary maxima among defined single-trial peaks of clustered neurons: {edge_fraction:.1%}.\n'
              + pd.DataFrame(checks).to_string(index=False) + '\n')
    (output/'summary.txt').write_text(report)
    (output/'methods.txt').write_text(
        'Use per-trial firing curves, with the existing 100 ms bins and 100 ms temporal Gaussian smoothing, '
        'but NO averaging across trials for the main analysis. Multiple bouts are averaged within trial. '
        'Peak search -0.5 to +0.5 s. States: B before -100 ms, N within ±100 ms, A after +100 ms; '
        '? is undefined, not inactivity. A sequence transition is the directed pair of successive states '
        'at adjacent original trial indices; never connect across missing source trials. Eligibility: '
        f'at least {cfg.minimum_transition_coverage:.0%} defined transitions for EACH event. '
        'Distance: fraction of directed transitions that differ at the SAME original trial pair, '
        'using only pairwise jointly defined transitions. Onset/offset distances receive equal weight. '
        f'Fewer than {cfg.minimum_pair_overlap} common transitions receives distance 1. '
        'Cluster joint onset/offset sequences by complete-linkage hierarchical clustering. Average linkage '
        'was checked and produced an outlier-dominated split; report that comparison too. Choose 2–8 groups '
        f'by maximum silhouette subject to minimum group size {cfg.minimum_cluster_size}; fallback exploratory '
        'two-way cut if none qualifies. This clusters aligned sequences, not only overall transition counts. '
        'Circular-shift null independently shifts each neuron by a random nonzero trial lag, using the same '
        'shift for onset and offset, and refits clustering and group-count selection. This tests excess '
        'alignment beyond individual state/run patterns, not biological causality or independence from '
        'shared task structure. Five-trial comparison uses centered chronological windows, split at trial '
        'gaps, requires three trials, and refits on the same neuron subset. Transition matrices shown are '
        'equal-neuron means of conditional next-state probabilities; absent starting states are excluded '
        'from that row mean. Missing estimates never constitute a fourth clustering state. No test of '
        'neural activation, inhibition, or discrete biological cell classes. Source trial IDs are zero-based.\n')
    OmegaConf.save(cfg,output/'config.yaml')
    print(report,flush=True)
    print(output,flush=True)
