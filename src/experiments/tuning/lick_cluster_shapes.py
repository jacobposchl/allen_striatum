"""Descriptive variability and response-shape summaries of fixed timing groups."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.lick_cluster_trial_activity import COLORS


def run(source, minimum_modulation):
    output = source / 'choice_aligned_activity'
    membership = pd.read_csv(source / 'cluster_membership.csv')
    units = pd.read_csv(source / 'units.csv')
    with np.load(output / 'cache/unit_trial_means.npz') as cache:
        rates, times = cache['smoothed_rate_hz'], cache['time_s']
        np.testing.assert_array_equal(cache['unit_id'], units.id)
    baseline = rates[:, :, (times >= -2) & (times < -1)].mean(-1)
    delta = rates - baseline[:, :, None]
    response = (times >= 0) & (times < 2)
    amplitude = np.max(abs(delta[:, :, response]), axis=-1)
    normalized = np.divide(delta, amplitude[:, :, None], out=np.full_like(delta, np.nan),
                           where=amplitude[:, :, None] >= minimum_modulation)
    records = []
    for c, condition in enumerate(CONDITIONS):
        for row in membership.loc[membership.condition.eq(condition) & membership.cluster.gt(0)].itertuples():
            u = row.unit_index
            early = delta[c,u,(times>=0)&(times<.2)].mean()
            delayed = delta[c,u,(times>=.2)&(times<.8)].mean()
            late = delta[c,u,(times>=1)&(times<2)].mean()
            peak_mask = (times >= 0) & (times < 1)
            peak = times[peak_mask][np.argmax(delta[c,u,peak_mask])]
            records.append(dict(condition=condition,cluster=row.cluster,unit_id=row.unit_id,
                                cell_label=row.cell_label,sorting=row.sorting,baseline_hz=baseline[c,u],
                                early_change_hz=early,delayed_change_hz=delayed,late_change_hz=late,
                                delayed_minus_early_hz=delayed-early,peak_time_0to1_s=peak,
                                modulation_hz=amplitude[c,u],shape_eligible=amplitude[c,u]>=minimum_modulation))
    features = pd.DataFrame(records)
    features.to_csv(output/'unit_response_shapes.csv',index=False)
    summaries = []
    for cohort in ['all','single_units']:
        subset = features if cohort=='all' else features.loc[features.sorting.eq('sua')]
        for keys, group in subset.groupby(['condition','cluster','cell_label']):
            summaries.append(dict(zip(['condition','cluster','cell_label'],keys)) | dict(
                cohort=cohort, units=len(group),shape_eligible=int(group.shape_eligible.sum()),
                median_early_hz=group.early_change_hz.median(),median_delayed_hz=group.delayed_change_hz.median(),
                median_late_hz=group.late_change_hz.median(),
                fraction_delayed_greater_than_early=(group.delayed_minus_early_hz>0).mean(),
                median_delayed_minus_early_hz=group.delayed_minus_early_hz.median()))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'response_shape_summary.csv',index=False)
    for label,color in COLORS.items():
        fig,axes=plt.subplots(3,4,figsize=(18,11),sharex=True,sharey=True)
        for c,condition in enumerate(CONDITIONS):
            for k in range(1,4):
                ax=axes[k-1,c]
                group=membership.loc[membership.condition.eq(condition)&membership.cluster.eq(k)&membership.cell_label.eq(label)]
                ids=group.unit_index.to_numpy()
                if not len(ids):
                    ax.set_visible(False)
                    continue
                curves=rates[c,ids]
                ax.plot(times,curves.T,color=color,lw=.55,alpha=.16)
                q1,median,q3=np.quantile(curves,[.25,.5,.75],axis=0)
                ax.fill_between(times,q1,q3,color=color,alpha=.28,linewidth=0)
                ax.plot(times,median,color=color,lw=2.5,label='Median + middle 50%')
                ax.plot(times,curves.mean(0),color='black',lw=1.2,ls='--',label='Mean')
                ax.axvline(0,color='#555555',ls=':',lw=1)
                ax.set(title=f'{condition.replace("_"," · ").upper()} · C{k}\nn={len(ids)} {label} units',
                       xlim=(-2,3),xlabel='Time from choice lick (s)',ylabel='Firing rate (Hz)')
                ax.tick_params(labelbottom=True,labelleft=True)
                ax.spines[['top','right']].set_visible(False)
        axes[0,0].legend(fontsize=9,frameon=False)
        fig.suptitle(f'{label} · Individual-unit responses and their spread',fontsize=19)
        fig.tight_layout(rect=(0,.09,1,.95))
        fig.text(.045,.025,'Faint lines: every unit’s trial-averaged response. Solid: median; shaded: 25th–75th percentiles; dashed black: mean.\n'
                 'Shared Hz scale within this figure; no units clipped. This shows between-unit variation after trial averaging, not trial-to-trial variability.',fontsize=11)
        fig.savefig(output/f'individual_variation_{label.lower()}.png',dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(18,10),sharex=True,sharey=True)
    colors=['#2878b5','#e1812c','#369b50']
    for l,label in enumerate(COLORS):
        for c,condition in enumerate(CONDITIONS):
            ax=axes[l,c]
            for k in range(1,4):
                ids=membership.loc[membership.condition.eq(condition)&membership.cluster.eq(k)&membership.cell_label.eq(label),'unit_index'].to_numpy()
                ids=ids[amplitude[c,ids]>=minimum_modulation]
                if not len(ids): continue
                curves=normalized[c,ids]
                q1,median,q3=np.quantile(curves,[.25,.5,.75],axis=0)
                ax.plot(times,median,color=colors[k-1],lw=2,label=f'C{k}: n={len(ids)}')
                ax.fill_between(times,q1,q3,color=colors[k-1],alpha=.12,linewidth=0)
            ax.axvline(0,color='black',ls=':',lw=1)
            ax.axhline(0,color='gray',lw=.6)
            ax.set(title=f'{condition.replace("_"," · ").upper()} · {label}',xlim=(-1,2),
                   xlabel='Time from choice lick (s)',ylabel='Normalized rate change')
            ax.legend(fontsize=9,frameon=False)
            ax.tick_params(labelbottom=True,labelleft=True)
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Response shape after removing each unit’s baseline and amplitude',fontsize=18)
    fig.tight_layout(rect=(0,.10,1,.95))
    fig.text(.045,.025,'Subtract each unit’s mean rate from −2 to −1 s, then divide by its maximum absolute change during 0–2 s.\n'
             f'Include units with ≥{minimum_modulation:g} Hz maximum modulation; curves are medians, shading is the middle 50% across units.\n'
             'Cluster identities are condition-specific. These are descriptive responses from the same session used to discover the groups.',fontsize=11)
    fig.savefig(output/'normalized_response_shapes.png',dpi=180)
    plt.close(fig)
    print(summary.loc[summary.cohort.eq('all')].to_string(index=False))
