"""Conditional neuron-label randomization tests in projected and original shape spaces."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters


def unique_neuron_incidence(neighbors, trial_units, tagged_units):
    """Binary neighborhood-by-neuron membership; repeated trials count once."""
    lookup = {unit: index for index, unit in enumerate(tagged_units)}
    columns = np.array([lookup.get(unit, -1) for unit in trial_units])[neighbors]
    rows = np.broadcast_to(np.arange(len(neighbors))[:, None], columns.shape)
    take = columns >= 0
    matrix = csr_matrix((np.ones(take.sum()), (rows[take], columns[take])),
                        shape=(len(neighbors), len(tagged_units)))
    matrix.data[:] = 1.
    return matrix


def label_permutations(tagged, repeats, rng, field='label', positive='D1', adjustment='ccf_acronym'):
    """Swap neuron identities within recording and the specified adjustment group."""
    assignments = np.tile(tagged[field].eq(positive).to_numpy(float)[:, None], (1, repeats+1))
    strata = []
    for _, group in tagged.groupby(['recording_file', adjustment]):
        rows = group.index.to_numpy()
        strata.append(rows)
        for rep in range(1, repeats+1):
            assignments[rows, rep] = rng.permutation(assignments[rows, 0])
    return assignments, strata


def conditional_moments(incidence, assignments, strata):
    """Exact conditional mean and SD under independent fixed-count stratum shuffles."""
    count = np.asarray(incidence.sum(axis=1)).ravel()
    mean = np.zeros(len(count))
    variance = np.zeros(len(count))
    for rows in strata:
        n = len(rows)
        local = np.asarray(incidence[:, rows].sum(axis=1)).ravel()
        probability = assignments[rows, 0].mean()
        mean += local * probability
        if n > 1:
            variance += local * (n-local)/(n-1) * probability*(1-probability)
    denominator = np.maximum(count, 1)
    return count, mean/denominator, np.sqrt(variance)/denominator


def evaluate_neighborhoods(table, incidence, assignments, strata, batch_size, prefix='d1', count_column='tagged_neurons'):
    count, expected, sd = conditional_moments(incidence, assignments, strata)
    eligible = (count > 0) & (sd > 1e-10)
    if not eligible.any():
        raise ValueError('No neighborhoods contain conditionally exchangeable neurons')
    # The displayed map sampled ~20 trials per neuron. Balance each query neuron exactly,
    # including the one with fewer trials and any neighborhoods with no randomization variance.
    frequency = table.loc[eligible].groupby('unit_index').unit_index.transform('size').to_numpy()
    weights = 1./frequency
    weights /= weights.sum()
    observed_fraction = (incidence @ assignments[:, 0])/np.maximum(count, 1)
    observed_excess = observed_fraction - expected
    observed_z = np.divide(observed_excess, sd, out=np.zeros(len(count)), where=eligible)
    rms = np.empty(assignments.shape[1])
    maxima = np.empty_like(rms)
    pointwise_exceed = np.zeros(len(count), dtype=int)
    for start in range(0, assignments.shape[1], batch_size):
        end = min(start+batch_size, assignments.shape[1])
        fractions = (incidence @ assignments[:, start:end])/np.maximum(count[:, None], 1)
        excess = fractions - expected[:, None]
        rms[start:end] = np.sqrt(weights @ (excess[eligible]**2))
        z = np.abs(excess[eligible]/sd[eligible, None])
        maxima[start:end] = z.max(axis=0)
        # Column zero is observed; counting it provides the +1 finite-permutation correction.
        pointwise_exceed[eligible] += np.sum(z >= np.abs(observed_z[eligible, None])-1e-12, axis=1)
    local = table[['cache_row','unit_index','umap_1','umap_2']].copy()
    local[count_column] = count.astype(int)
    local[f'{prefix}_fraction'] = np.where(count > 0, observed_fraction, np.nan)
    local[f'expected_{prefix}_fraction'] = np.where(count > 0, expected, np.nan)
    local[f'excess_{prefix}_fraction'] = np.where(count > 0, observed_excess, np.nan)
    local['null_sd'] = sd
    local['z'] = np.where(eligible, observed_z, np.nan)
    local['pointwise_p'] = np.where(eligible, pointwise_exceed/assignments.shape[1], np.nan)
    return local, rms, maxima


def run(cfg):
    require_compute()
    source, output = resolve(cfg.source), resolve(cfg.output)
    saved_cfg = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(saved_cfg.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Cached UMAP has incompatible unit eligibility')
    table = pd.read_csv(source/'trial_coordinates.csv')
    units = table.drop_duplicates('unit_index')
    for field in ['global_unit_id','label','animal','recording_file','ccf_acronym']:
        if table.groupby('unit_index')[field].nunique().max() != 1:
            raise ValueError(f'Inconsistent neuron metadata: {field}')
    comparison = cfg.get('comparison','cell_type')
    if comparison == 'cell_type':
        field, positive, negative, adjustment = 'label','D1','D2','ccf_acronym'
        count_column = 'tagged_neurons'
        adjustment_name = 'region'
    elif comparison == 'region':
        field, positive, negative, adjustment = 'ccf_acronym','CP','ACB','label'
        count_column = 'local_neurons'
        adjustment_name = 'cell type'
    else:
        raise ValueError(f'Unknown comparison: {comparison}')
    prefix = positive.lower()
    tagged = units[units[field].isin([positive,negative])].reset_index(drop=True)
    assignments, strata = label_permutations(tagged, cfg.permutations, np.random.default_rng(cfg.seed),field,positive,adjustment)
    strata_table = tagged.groupby(['animal','recording_file',adjustment,field]).size().unstack(fill_value=0).reset_index()
    strata_table['exchangeable'] = strata_table[positive].gt(0) & strata_table[negative].gt(0)
    output.mkdir(parents=True,exist_ok=True)
    strata_table.to_csv(output/'permutation_strata.csv',index=False)
    cached = np.load(resolve(cfg.reconstructions))
    if str(cached['fingerprint']) != saved_cfg.resolved.source_fingerprint:
        raise ValueError('Reconstruction fingerprint mismatch')
    rates = cached['rates'][table.cache_row.to_numpy()]
    features = rates-rates.mean(axis=1,keepdims=True)
    norm = np.linalg.norm(features,axis=1,keepdims=True)
    if not np.isfinite(features).all() or np.any(norm <= 0):
        raise ValueError('Nonfinite or flat trial shape in saved UMAP')
    features /= norm
    spaces = {'UMAP':table[['umap_1','umap_2']].to_numpy(), 'Original shapes':features}
    results, summaries = {}, []
    for name, coordinates in spaces.items():
        print(f'{name}: finding {cfg.neighborhood_trials} nearest trial shapes.',flush=True)
        neighbors = NearestNeighbors(n_neighbors=cfg.neighborhood_trials).fit(coordinates).kneighbors(coordinates,return_distance=False)
        incidence = unique_neuron_incidence(neighbors,table.unit_index.to_numpy(),tagged.unit_index.to_numpy())
        print(f'{name}: testing {cfg.permutations:,} neuron-label permutations.',flush=True)
        local, rms, maxima = evaluate_neighborhoods(table,incidence,assignments,strata,cfg.permutation_batch_size,prefix,count_column)
        p = (1+np.sum(rms[1:]>=rms[0]))/(cfg.permutations+1)
        results[name] = (local,rms,maxima)
        summaries.append(dict(space=name,neighborhood_trials=cfg.neighborhood_trials,
            observed_rms_pp=100*rms[0],null_mean_rms_pp=100*rms[1:].mean(),
            null_low_rms_pp=100*np.quantile(rms[1:],.025),null_high_rms_pp=100*np.quantile(rms[1:],.975),
            rms_ratio=rms[0]/rms[1:].mean(),permutation_p=p,
            testable_neighborhoods=int(local.z.notna().sum()),median_local_neurons=float(local[count_column].median())))
    summary = pd.DataFrame(summaries)
    # Holm correction over the UMAP and original-shape global tests.
    order = np.argsort(summary.permutation_p.to_numpy())
    adjusted = np.minimum(1,np.maximum.accumulate(summary.permutation_p.to_numpy()[order]*(len(order)-np.arange(len(order)))))
    summary.loc[order,'holm_p'] = adjusted
    # Search-corrected local p values: maximum absolute standardized enrichment across
    # every neighborhood in BOTH spaces in each shared neuron-label permutation.
    maxima = np.maximum.reduce([result[2][1:] for result in results.values()])
    sorted_maxima = np.sort(maxima)
    for name,(local,rms,_) in results.items():
        p = (1+len(maxima)-np.searchsorted(sorted_maxima,np.abs(local.z.to_numpy())-1e-12,side='left'))/(len(maxima)+1)
        local['familywise_p'] = np.where(local.z.notna(),p,np.nan)
        summary.loc[summary.space.eq(name),'significant_neighborhoods_fwer'] = int(local.familywise_p.lt(.05).sum())
        stem = 'umap' if name=='UMAP' else 'original_shapes'
        local.to_csv(output/f'{stem}_local_enrichment.csv',index=False)
    summary.to_csv(output/'global_enrichment_tests.csv',index=False)
    pd.DataFrame({name:result[1][1:]*100 for name,result in results.items()}).to_csv(output/'permutation_rms_pp.csv',index=False)
    cfg.resolved = dict(source_fingerprint=saved_cfg.resolved.source_fingerprint,
        units=len(units),compared_units=len(tagged),positive_label=positive,negative_label=negative,
        positive_units=int(tagged[field].eq(positive).sum()),negative_units=int(tagged[field].eq(negative).sum()),
        exchangeable_units=int(strata_table.loc[strata_table.exchangeable,[positive,negative]].to_numpy().sum()),
        permutation=f'{positive}/{negative} labels shuffled among eligible neurons within recording and {adjustment_name}; all neuron trials fixed; untagged identities fixed for cell-type comparisons',
        expected=f'Exact neighborhood-specific expectation conditional on its distinct eligible neurons and stratum {positive}/{negative} counts',
        global_statistic=f'RMS local {positive} fraction minus conditional expectation; equal query-neuron weighting',
        global_correction='Holm across UMAP and original 110-bin normalized-shape global tests',
        local_correction='Maximum absolute standardized enrichment across all neighborhoods in both spaces; exact hypergeometric null SD',
        neighborhoods='100 nearest trial dots including self; distinct eligible neurons counted once; zero-variance neighborhoods excluded from tests'.replace('100',str(cfg.neighborhood_trials)),
        scope='Frozen UMAP coordinates and held-out trial reconstructions; no refitting, no discrete clusters inferred')
    OmegaConf.save(cfg,output/'config.yaml')
    print(summary.to_string(index=False),flush=True)
    from src.experiments.responses.dunl_shape_enrichment_plot import draw
    draw(results,summary,output,positive,negative,adjustment_name)
