"""Cross-condition membership and within-unit timing comparisons."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.experiments.tuning.lick_timing_clusters import CONDITIONS

PAIRS = [
    ('left_omission', 'right_omission', 'Omissions: left → right'),
    ('left_reward', 'left_omission', 'Left choices: reward → omission'),
    ('right_reward', 'right_omission', 'Right choices: reward → omission'),
]
LABELS = {
    'left_reward': ['C1: near lick', 'C2: intermediate / mixed', 'C3: delayed'],
    'left_omission': ['C1: near lick', 'C2: delayed'],
    'right_reward': ['C1: near lick / lead', 'C2: delayed'],
    'right_omission': ['C1: near lick', 'C2: delayed'],
}


def contingency(a, b, na, nb):
    observed = np.zeros((na, nb), int)
    np.add.at(observed, (a - 1, b - 1), 1)
    expected = np.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    enrichment = np.divide(observed, expected, out=np.full_like(expected, np.nan), where=expected > 0)
    return observed, expected, enrichment


def run(cfg):
    source = Path(cfg.output)
    output = source / 'cross_condition'
    output.mkdir(exist_ok=True)
    membership = pd.read_csv(source / 'cluster_membership.csv')
    with np.load(source / 'cache/profiles.npz') as cache:
        lag = cache['lag']
    all_pairs, summaries, cells = [], [], []
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    for ax, (first, second, title) in zip(axes, PAIRS):
        a = membership.loc[membership.condition.eq(first) & membership.cluster.gt(0)]
        b = membership.loc[membership.condition.eq(second) & membership.cluster.gt(0)]
        paired = a.merge(b, on=['unit_index', 'unit_id', 'region', 'sorting', 'cell_label'], suffixes=('_a', '_b'), validate='one_to_one')
        ca, cb = CONDITIONS.index(first), CONDITIONS.index(second)
        paired['condition_a'], paired['condition_b'] = first, second
        shared_counts, delta, rms = [], [], []
        for row in paired.itertuples():
            x, y = lag[ca, row.unit_index], lag[cb, row.unit_index]
            shared = np.isfinite(x) & np.isfinite(y)
            shared_counts.append(int(shared.sum()))
            enough = shared.sum() >= cfg.minimum_shared_windows
            delta.append(float(np.median(y[shared] - x[shared])) if enough else np.nan)
            rms.append(float(np.sqrt(np.mean((y[shared] - x[shared]) ** 2))) if enough else np.nan)
        paired['shared_windows'] = shared_counts
        paired['median_lag_b_minus_a_s'] = delta
        paired['rms_lag_difference_s'] = rms
        all_pairs.append(paired)
        na, nb = len(LABELS[first]), len(LABELS[second])
        for cohort, subset in [('all', paired), ('single_units', paired.loc[paired.sorting.eq('sua')])]:
            observed, expected, enrichment = contingency(subset.cluster_a.to_numpy(), subset.cluster_b.to_numpy(), na, nb)
            equal_groups = na == nb
            agreement = np.trace(observed) / len(subset) if equal_groups else np.nan
            chance = np.trace(expected) / len(subset) if equal_groups else np.nan
            summaries.append(dict(condition_a=first, condition_b=second, cohort=cohort, units=len(subset),
                                  adjusted_rand_index=adjusted_rand_score(subset.cluster_a, subset.cluster_b),
                                  agreement=agreement, chance_agreement=chance,
                                  cohen_kappa=(agreement-chance)/(1-chance) if equal_groups else np.nan,
                                  matched_time_units=int(subset.median_lag_b_minus_a_s.notna().sum()),
                                  median_within_unit_lag_change_s=subset.median_lag_b_minus_a_s.median(),
                                  median_within_unit_rms_s=subset.rms_lag_difference_s.median()))
            for i in range(na):
                for j in range(nb):
                    cells.append(dict(condition_a=first, condition_b=second, cohort=cohort, cluster_a=i+1, cluster_b=j+1,
                                      observed=int(observed[i,j]), expected=expected[i,j], enrichment=enrichment[i,j],
                                      row_fraction=observed[i,j]/observed[i].sum() if observed[i].sum() else np.nan))
        observed, expected, enrichment = contingency(paired.cluster_a.to_numpy(), paired.cluster_b.to_numpy(), na, nb)
        im = ax.imshow(enrichment, cmap='RdBu_r', vmin=0, vmax=2, aspect='auto')
        for i in range(na):
            for j in range(nb):
                ax.text(j, i, f'{observed[i,j]} units\n{observed[i,j]/observed[i].sum():.0%} of row\n{enrichment[i,j]:.2f}× chance',
                        ha='center', va='center', fontsize=11,
                        color='white' if abs(enrichment[i,j]-1)>.65 else 'black')
        ax.set(xticks=range(nb), xticklabels=LABELS[second], yticks=range(na), yticklabels=LABELS[first],
               xlabel=second.replace('_',' ').title(), ylabel=first.replace('_',' ').title(),
               title=f'{title}\n{len(paired)} shared units')
        ax.tick_params(axis='both', length=0)
    fig.suptitle('Do the same units occupy similar timing groups across conditions?', fontsize=17)
    fig.subplots_adjust(left=.11, right=.93, bottom=.24, top=.81, wspace=.75)
    cax = fig.add_axes([.95,.29,.012,.46])
    fig.colorbar(im, cax=cax, label='Observed / expected overlap')
    fig.text(.06,.065,'Chance preserves the group sizes among units eligible in both conditions; 1× = expected overlap under independent assignments.\n'
             'Original groups retained: left reward has three groups, so its cluster numbers cannot be compared directly with omission.\n'
             'All CP/ACB single + multi-units; groups are descriptive and overlapping. Shared-window timing differences and SUA-only results are saved separately.', fontsize=10)
    fig.savefig(output/'group_overlap.png', dpi=180)
    plt.close(fig)
    pd.concat(all_pairs, ignore_index=True).to_csv(output/'paired_unit_assignments.csv', index=False)
    pd.DataFrame(cells).to_csv(output/'group_overlap.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'comparison_summary.csv', index=False)
    print(summary.to_string(index=False))
    print(pd.DataFrame(cells).query("cohort == 'all'").to_string(index=False))
