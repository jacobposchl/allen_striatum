"""Descriptive, local dynamic-neighborhood subgroup discovery without held-out filtering."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import pairwise_distances

from src.common.analysis import sha256
from src.data.io import require_compute


def cohesion(distance, membership):
    """Per-group between-minus-within cosine distance; larger means tighter grouping."""
    distance = np.atleast_3d(distance) if distance.ndim == 3 else distance[None]
    masks = np.atleast_2d(membership).astype(float)
    size = masks.sum(1)
    within_sum = np.einsum('gu,tuv,gv->gt', masks, distance, masks, optimize=True)
    row_sum = masks @ distance.sum(-1).T
    within = within_sum/(size*(size-1))[:, None]
    between = (row_sum-within_sum)/(size*(distance.shape[-1]-size))[:, None]
    return between-within, within, between


def local_candidates(near, background, cfg):
    groups, methods, seen = [], [], set()
    for name, matrix in [('local_distance', near), ('local_change', near-background)]:
        matrix = (matrix+matrix.T)/2
        condensed = squareform(matrix, checks=False)
        condensed -= min(0, condensed.min())
        tree = linkage(condensed, method='average')
        cuts = cut_tree(tree, n_clusters=list(cfg.cluster_counts))
        for column, count in enumerate(cfg.cluster_counts):
            for label in np.unique(cuts[:, column]):
                mask = cuts[:, column] == label
                if mask.sum() > len(mask)/2:
                    mask = ~mask
                key = tuple(np.flatnonzero(mask))
                if not cfg.minimum_group_units <= len(key) <= cfg.maximum_group_units or key in seen:
                    continue
                seen.add(key)
                groups.append(mask)
                methods.append(f'{name}_k{count}')
    return np.asarray(groups), methods


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    table = pd.read_csv(source/'trials.csv')
    units = pd.read_csv(source/'units.csv')
    with np.load(source/'cache/trained_full.npz') as cache:
        dynamic, embedding = cache['dynamic'], cache['embedding']
        if not np.array_equal(cache['unit_indices'], np.arange(len(units))):
            raise ValueError('Neuron embedding order differs from unit metadata')
    with np.load(source/'cache/behavior_controls.npz') as cache:
        rates = cache['rates']
    times = table.goCue_start_time.to_numpy()
    dynamic_distance = pairwise_distances(dynamic.reshape(len(table), -1).astype(float), metric='cosine')
    gap = abs(times[:, None]-times[None])
    eligible = (gap <= cfg.local_radius_s) & ~np.eye(len(table), dtype=bool)
    nearest = np.argsort(np.where(eligible, dynamic_distance, np.inf), axis=1)[:, :cfg.neighborhood_trials-1]
    neighborhoods = np.column_stack([np.arange(len(table)), nearest])
    embedding /= np.linalg.norm(embedding, axis=-1, keepdims=True)
    matrices = np.maximum(1-embedding @ embedding.swapaxes(-1, -2), 0)
    diagonal = np.arange(len(units))
    matrices[:, :, diagonal, diagonal] = 0
    candidates, records = [], []
    for phase in range(2):
        print(f'Scanning {len(table)} local neighborhoods: {("pre", "post")[phase]}-cue', flush=True)
        for anchor, neighbors in enumerate(neighborhoods):
            background = np.flatnonzero((gap[anchor] <= cfg.local_radius_s) & ~np.isin(np.arange(len(table)), neighbors))
            near = matrices[neighbors, phase].mean(0)
            context = matrices[background, phase].mean(0)
            groups, methods = local_candidates(near, context, cfg)
            if not len(groups):
                continue
            values, within, between = cohesion(matrices[neighbors, phase], groups)
            baseline, _, _ = cohesion(context, groups)
            # The lower quartile favors patterns seen on several nearby trials,
            # while remaining descriptive and allowing short-lived neighborhoods.
            gain = np.quantile(values, .25, axis=1)-baseline[:, 0]
            activity = (groups.astype(float) @ (rates[neighbors, phase] > 0).mean(0))/groups.sum(1)
            compact = groups.sum(1) <= cfg.example_maximum_units
            active = activity >= cfg.example_minimum_active_fraction
            choices = {'unrestricted': int(np.argmax(gain))}
            if np.any(compact & active):
                choices['active_zoom'] = int(np.argmax(np.where(compact & active, gain, -np.inf)))
            for category, winner in choices.items():
                index = len(candidates)
                mask = groups[winner]
                record = dict(candidate=index, anchor_row=anchor, anchor_trial=int(table.stored_trial_index.iloc[anchor]),
                              anchor_min=times[anchor]/60, phase=('pre', 'post')[phase], category=category,
                              group_units=int(mask.sum()), method=methods[winner], local_gain=gain[winner],
                              neighborhood_score=values[winner].mean(), background_score=baseline[winner, 0],
                              within_distance=within[winner].mean(), between_distance=between[winner].mean(),
                              active_fraction=activity[winner], above_background_trials=int(np.sum(values[winner]>baseline[winner, 0])),
                              neighborhood_start_min=times[neighbors].min()/60, neighborhood_stop_min=times[neighbors].max()/60)
                records.append(record)
                candidates.append(dict(record=record, membership=mask, neighbors=neighbors, background=background, phase_index=phase))
    scores = pd.DataFrame(records)
    scores.to_csv(output/'local_candidates.csv', index=False)
    # Choose contrasting recording periods for illustration, never as a significance test.
    relative = (times-times.min())/(times.max()-times.min())
    periods = [('A', 0, .3), ('B', .3, .7), ('C', .7, 1.00001)]
    selected = []
    for name, low, high in periods:
        subset = scores.loc[scores.category.eq('active_zoom') & scores.local_gain.gt(0)
                            & scores.anchor_row.map(lambda row: low <= relative[row] < high)].sort_values('local_gain', ascending=False)
        for row in subset.itertuples():
            candidate = candidates[row.candidate]
            if any(np.sum(candidate['membership'] & old['membership']) / np.sum(candidate['membership'] | old['membership']) > .65
                   for old in selected):
                continue
            candidate['name'] = name
            selected.append(candidate)
            break
    if not selected:
        raise ValueError('No positive active local examples available')
    summaries, memberships, traces, selected_trials = [], [], [], []
    for candidate in selected:
        record = candidate['record'].copy()
        mask, phase, name = candidate['membership'], candidate['phase_index'], candidate['name']
        values, within, between = cohesion(matrices[:, phase], mask)
        value = values[0]
        strongest = value >= np.quantile(value, .9)
        rate = rates[:, phase, mask].mean(1)
        active = (rates[:, phase, mask] > 0).mean(1)
        members = units.loc[mask]
        record.update(example=name, CP=int(members.ccf_acronym.eq('CP').sum()), ACB=int(members.ccf_acronym.eq('ACB').sum()),
                      D1=int(members.label.eq('D1').sum()), D2=int(members.label.eq('D2').sum()),
                      SUA=int(members.decoder_label.eq('sua').sum()), MUA=int(members.decoder_label.eq('mua').sum()),
                      strong_trials=int(strongest.sum()), strong_early=int(np.sum(strongest & (relative<.3))),
                      strong_middle=int(np.sum(strongest & (relative>=.3) & (relative<.7))),
                      strong_late=int(np.sum(strongest & (relative>=.7))))
        summaries.append(record)
        for unit_index in np.flatnonzero(mask):
            memberships.append(dict(example=name, unit_index=int(unit_index), **units.iloc[unit_index].to_dict()))
        for i in range(len(table)):
            traces.append(dict(example=name, stored_trial_index=int(table.stored_trial_index.iloc[i]), time_min=times[i]/60,
                               cohesion=value[i], within_distance=within[0, i], between_distance=between[0, i],
                               group_rate_hz=rate[i], active_fraction=active[i], strong=bool(strongest[i]),
                               selected_neighbor=bool(i in candidate['neighbors'])))
        for rank, i in enumerate(candidate['neighbors']):
            selected_trials.append(dict(example=name, dynamic_rank=rank, trial_row=int(i),
                                         stored_trial_index=int(table.stored_trial_index.iloc[i]), time_min=times[i]/60,
                                         choice=int(table.choice.iloc[i]), reward=int(table.reward.iloc[i]),
                                         cohesion=value[i], active_fraction=active[i], group_rate_hz=rate[i],
                                         dynamic_distance=dynamic_distance[candidate['record']['anchor_row'], i]))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'examples.csv', index=False)
    pd.DataFrame(memberships).to_csv(output/'memberships.csv', index=False)
    pd.DataFrame(traces).to_csv(output/'session_traces.csv', index=False)
    pd.DataFrame(selected_trials).to_csv(output/'example_trials.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_extraction_sha256=sha256(source/'cache/extraction.yaml'),
                    scope='All 523 valid December 10 trials, all 318 CP/ACB SUA/MUA units; no held-out filtering, no p-values',
                    neighborhoods='Anchor plus five closest original 64D pre/post dynamic states within +/-10 min; adjacent trials allowed',
                    groups='Average-linkage on phase-specific neighborhood mean cosine matrices and changes from local background; enumerate cluster cuts',
                    score='Mean cosine distance to other neurons minus mean distinct within-group cosine distance',
                    ranking='Neighborhood lower-quartile cohesion minus local-background mean; selected and displayed on same data',
                    examples='One positive compact active example per early/middle/late anchor period; >=50% active unit-windows; avoid near-duplicate groups; unrestricted candidates also saved',
                    strong='Top 10% of the same fixed group\'s cohesion scores across this recording; descriptive display threshold, not a significance criterion')
    OmegaConf.save(OmegaConf.create(settings), output/'config.yaml')
    from src.experiments.forecasting.local_neuron_pattern_plots import plot_results
    plot_results(table, units, matrices, rates, selected, output)
    print(summary.round(4).to_string(index=False), flush=True)
    print(f'Saved exploratory local patterns: {output}', flush=True)
