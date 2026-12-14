"""Matched neuron-level randomization with equal recording and animal weighting."""
import numpy as np
import pandas as pd


def matched_usage(units, values, field, positive, negative, adjustment, cfg, rate_match=False):
    selected = units[units[field].isin([positive, negative])].copy()
    selected['rate_bin'] = 0
    base = ['animal', 'recording_file', adjustment]
    if rate_match:
        for _, group in selected.groupby(base):
            bins = pd.qcut(group.mean_rate_hz, q=cfg.rate_bins, labels=False, duplicates='drop')
            selected.loc[group.index, 'rate_bin'] = bins.fillna(0).astype(int)
    comparison = f'{positive} minus {negative}'
    control = 'rate matched' if rate_match else 'primary'
    rng = np.random.default_rng(cfg.seed)
    strata = []
    for key, group in selected.groupby(base+['rate_bin']):
        indicator = group[field].eq(positive).to_numpy()
        n_positive, n_negative = int(indicator.sum()), int((~indicator).sum())
        record = dict(animal=key[0], recording_file=key[1], adjustment=str(key[2]),
                      rate_bin=int(key[3]), positive_units=n_positive, negative_units=n_negative,
                      exchangeable=min(n_positive, n_negative) > 0,
                      comparison=comparison, control=control)
        strata.append(record)
        if not record['exchangeable']:
            continue
        features = values[group.index.to_numpy()]
        assignments = rng.permuted(np.tile(indicator, (cfg.permutations+1, 1)), axis=1)
        assignments[0] = indicator
        weights = assignments/n_positive-(1-assignments)/n_negative
        record.update(weight=n_positive*n_negative/(n_positive+n_negative),
                      effects=weights@features,
                      positive=features[indicator].mean(axis=0),
                      negative=features[~indicator].mean(axis=0))
    usable = [record for record in strata if record['exchangeable']]
    if not usable:
        raise ValueError(f'No exchangeable neurons for {comparison}, {control}')
    recordings = []
    for key in sorted({(r['animal'], r['recording_file']) for r in usable}):
        local = [r for r in usable if (r['animal'], r['recording_file']) == key]
        weight = np.array([r['weight'] for r in local])
        recordings.append(dict(animal=key[0], recording_file=key[1], **{
            name: np.average(np.stack([r[name] for r in local]), axis=0, weights=weight)
            for name in ['effects', 'positive', 'negative']}))
    animals = []
    for animal in sorted({r['animal'] for r in recordings}):
        local = [r for r in recordings if r['animal'] == animal]
        animals.append(dict(animal=animal, **{
            name: np.mean([r[name] for r in local], axis=0)
            for name in ['effects', 'positive', 'negative']}))
    effect, pos, neg = [np.mean([r[name] for r in animals], axis=0)
                       for name in ['effects', 'positive', 'negative']]
    distance = .5*np.abs(effect).sum(axis=1)
    global_p = (1+np.sum(distance[1:] >= distance[0]-1e-12))/(cfg.permutations+1)
    p = (1+np.sum(np.abs(effect[1:]) >= np.abs(effect[0])-1e-12, axis=0))/(cfg.permutations+1)
    base_record = dict(comparison=comparison, control=control, animals=len(animals),
                       recordings=len(recordings),
                       positive_units=sum(r['positive_units'] for r in usable),
                       negative_units=sum(r['negative_units'] for r in usable))
    summary = dict(**base_record, profile_distance_pp=100*distance[0],
                   permutation_p=global_p, null_mean_distance_pp=100*distance[1:].mean())
    kernel_results = pd.DataFrame(dict(kernel=np.arange(1, values.shape[1]+1),
        positive_share_pct=100*pos, negative_share_pct=100*neg,
        difference_pp=100*effect[0], permutation_p=p, **base_record))
    animal_rows = [dict(animal=r['animal'], kernel=i+1,
        positive_share_pct=100*r['positive'][i], negative_share_pct=100*r['negative'][i],
        difference_pp=100*r['effects'][0, i], comparison=comparison, control=control)
        for r in animals for i in range(values.shape[1])]
    strata_table = pd.DataFrame([{k: v for k, v in r.items() if k not in
                                ['weight', 'effects', 'positive', 'negative']} for r in strata])
    return kernel_results, summary, pd.DataFrame(animal_rows), strata_table
