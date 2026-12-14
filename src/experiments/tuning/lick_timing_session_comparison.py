"""Compare lag offsets with equal weighting of eligible units in each region."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def compare(sources, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, anatomy = [], []
    for source in map(Path, sources):
        units = pd.read_csv(source / 'units.csv')
        session = source.parent.name
        for region in ['CP', 'ACB']:
            count = int(units.ccf_acronym.eq(region).sum())
            anatomy.append(dict(session=session, region=region, units=count, fraction=count / len(units)))
        with np.load(source / 'cache/profiles.npz') as cache:
            lag = cache['lag']
            assert np.all(cache['stops'] - cache['starts'] == 300)
            assert np.all(np.diff(cache['starts']) == 150)
            np.testing.assert_array_equal(np.isfinite(lag), np.isfinite(cache['signed_r']) & (abs(cache['signed_r']) >= .15))
        for c, condition in enumerate(CONDITIONS):
            for u in np.flatnonzero(np.isfinite(lag[c]).sum(1) >= 3):
                values = lag[c, u, np.isfinite(lag[c, u])]
                rows.append(dict(session=session, condition=condition, unit_id=int(units.id.iloc[u]),
                                 region=units.ccf_acronym.iloc[u], sorting=units.decoder_label.iloc[u],
                                 windows=len(values), nonzero_fraction=np.mean(abs(values) > 1e-8),
                                 offset_200ms_fraction=np.mean(abs(values) >= .2 - 1e-8),
                                 lead_200ms_fraction=np.mean(values <= -.2 + 1e-8),
                                 follow_200ms_fraction=np.mean(values >= .2 - 1e-8),
                                 boundary_fraction=np.mean(abs(values) >= 1 - 1e-8)))
    per_unit = pd.DataFrame(rows)
    summary = []
    metrics = [name for name in per_unit if name.endswith('_fraction')]
    for (session, condition), part in per_unit.groupby(['session', 'condition'], sort=False):
        for region in ['All', 'CP', 'ACB']:
            regional = part if region == 'All' else part.loc[part.region.eq(region)]
            for sorting in ['all', 'sua']:
                subset = regional if sorting == 'all' else regional.loc[regional.sorting.eq(sorting)]
                summary.append(dict(session=session, condition=condition, region=region, sorting=sorting,
                                    units=len(subset), **subset[metrics].mean().to_dict()))
    summary = pd.DataFrame(summary)
    per_unit.to_csv(output / 'unit_lag_offsets.csv', index=False)
    summary.to_csv(output / 'lag_offset_summary.csv', index=False)
    pd.DataFrame(anatomy).to_csv(output / 'anatomy.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    sessions = per_unit.session.unique()
    for ax, region in zip(axes, ['All', 'CP', 'ACB']):
        for i, session in enumerate(sessions):
            part = summary.loc[summary.session.eq(session) & summary.region.eq(region) & summary.sorting.eq('all')].set_index('condition').loc[CONDITIONS]
            ax.bar(np.arange(4) + (i - .5) * .36, part.offset_200ms_fraction * 100, .36,
                   label=session, color=['#526b9b', '#cf7a32'][i])
        ax.set(title=region, xticks=range(4), xticklabels=['Left\nreward', 'Left\nomission', 'Right\nreward', 'Right\nomission'], ylim=(0,100))
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Windows with |peak lag| ≥200 ms (%)\nMean across eligible units')
    axes[0].legend(fontsize=9, frameon=False)
    fig.suptitle('Substantial lick-relative offsets occur in both sessions', fontsize=15)
    fig.tight_layout(rect=(0,.14,1,.94))
    fig.text(.07,.04,'Same 5-min windows / 2.5-min stride; |r| ≥0.15; ≥3 eligible windows per unit. Each unit has equal weight.\nIncludes single + multi-units and clipped ±1-s peaks; no display-based lag filter. Descriptive comparison, not a significance test.',fontsize=10)
    fig.savefig(output / 'session_lag_comparison.png', dpi=180)
    plt.close(fig)
    print(summary.loc[summary.region.eq('All')].to_string(index=False))
