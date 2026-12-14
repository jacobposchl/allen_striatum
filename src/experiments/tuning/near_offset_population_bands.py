"""Quantify shared near-offset peak timing and distinguish short-bout alignment."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr


def shift_reference(near, defined, conditions, repeats, rng):
    """Shift each neuron's valid/near flags together within choice/outcome sequences."""
    simulations = np.empty((repeats, near.shape[1]))
    unit_rows = np.arange(near.shape[0])[:, None]
    for condition in np.unique(conditions):
        columns = np.flatnonzero(conditions == condition)
        local_near, local_defined = near[:, columns], defined[:, columns]
        count = len(columns)
        for iteration in range(repeats):
            shifts = rng.integers(0, count, size=(near.shape[0], 1))
            index = (np.arange(count)[None] + shifts) % count
            numerator = local_near[unit_rows, index].sum(0)
            denominator = local_defined[unit_rows, index].sum(0)
            simulations[iteration, columns] = np.divide(numerator, denominator,
                out=np.full(count, np.nan), where=denominator > 0)
    if not np.isfinite(simulations).all():
        raise ValueError('Undefined population fraction in circular-shift reference')
    observed = near.sum(0) / defined.sum(0)
    mean, std = simulations.mean(0), simulations.std(0)
    if (std <= 0).any():
        raise ValueError('Degenerate shift reference')
    maxima = ((simulations - mean) / std).max(1)
    observed_z = (observed - mean) / std
    max_fraction = (1 + (maxima[:, None] >= observed_z[None]).sum(0)) / (1 + repeats)
    threshold = np.quantile(maxima, .95)
    return pd.DataFrame(dict(reference_mean=mean,
        pointwise_upper_95=np.quantile(simulations, .95, axis=0),
        simultaneous_upper_95=mean + threshold * std,
        reference_z=observed_z, max_reference_fraction=max_fraction))


def run(cfg):
    root, output = Path(cfg.source), Path(cfg.output)
    trials = pd.read_csv(root / 'pooled_trials/trials.csv')
    one = root / 'pooled_trials/by_outcome/rolling_1trials'
    with np.load(root / 'cache/peak_timing.npz') as cache:
        ids, events = cache['unit_ids'], cache['event_types']
    onset = int(np.flatnonzero(events == 'onset')[0]); offset = int(np.flatnonzero(events == 'offset')[0])
    latencies = np.full((len(ids), len(trials), 2), np.nan)
    filled = np.zeros(len(trials), bool)
    for outcome in ['rewarded', 'omission']:
        with np.load(one / 'cache' / f'{outcome}_peak_timing.npz') as cache:
            np.testing.assert_array_equal(cache['unit_ids'], ids)
            locations = pd.Index(trials.trial_index).get_indexer(cache['trial_index'])
            if (locations < 0).any() or filled[locations].any():
                raise ValueError('Invalid single-trial timing mapping')
            latencies[:, locations] = cache['latency_s']; filled[locations] = True
    if not filled.all():raise ValueError('Incomplete trial coverage')
    audit = pd.read_csv(root / 'bout_boundary_audit/bout_checks.csv')
    behavior = audit.groupby('trial_index').agg(mean_duration_s=('duration_s', 'mean'),
        minimum_duration_s=('duration_s', 'min'), maximum_duration_s=('duration_s', 'max'),
        total_lick_contacts=('lick_contacts', 'sum'), single_lick_bouts=('lick_contacts', lambda x: (x == 1).sum()),
        audit_bouts=('event_index', 'size'),
        max_offset_change_04_s=('offset_change_gap_0.4_s', lambda x: abs(x).max()),
        max_offset_change_06_s=('offset_change_gap_0.6_s', lambda x: abs(x).max()))
    table = trials.merge(behavior, left_on='trial_index', right_index=True, how='left', validate='one_to_one')
    np.testing.assert_array_equal(table.bouts, table.audit_bouts)
    table['outcome'] = np.where(table.condition.str.endswith('_reward'), 'rewarded', 'omission')
    table['choice'] = np.where(table.condition.str.startswith('left'), 'left', 'right')
    table['single_lick_trial'] = table.bouts.eq(1) & table.total_lick_contacts.eq(1)
    table['long_single_bout'] = table.bouts.eq(1) & table.minimum_duration_s.gt(float(cfg.long_bout_s))
    defined = np.isfinite(latencies[:, :, offset])
    near = defined & (abs(latencies[:, :, offset]) <= float(cfg.near_seconds) + 1e-10)
    near_onset = np.isfinite(latencies[:, :, onset]) & (abs(latencies[:, :, onset]) <= float(cfg.near_seconds) + 1e-10)
    table['defined_neurons'] = defined.sum(0)
    table['near_offset_neurons'] = near.sum(0)
    table['near_offset_fraction'] = near.sum(0) / defined.sum(0)
    table['near_offset_fraction_all_units'] = near.mean(0)
    table['near_onset_fraction'] = near_onset.sum(0) / np.isfinite(latencies[:, :, onset]).sum(0)
    if table.defined_neurons.min() < int(cfg.minimum_defined_neurons):
        raise ValueError('Some trials have insufficient defined peaks for the population comparison')
    rng = np.random.default_rng(int(cfg.seed))
    reference = shift_reference(near, defined, table.condition.to_numpy(), int(cfg.shuffles), rng)
    table = pd.concat([table.reset_index(drop=True), reference], axis=1)
    long = table.long_single_bout.to_numpy()
    long_reference = shift_reference(near[:, long], defined[:, long], table.loc[long, 'condition'].to_numpy(),
                                     int(cfg.shuffles), rng)
    for name in long_reference:
        table.loc[long, 'long_' + name] = long_reference[name].to_numpy()
    summary = []
    for (outcome, choice), part in table.groupby(['outcome', 'choice']):
        summary.append(dict(outcome=outcome, choice=choice, trials=len(part),
            mean_near_fraction=part.near_offset_fraction.mean(), median_near_fraction=part.near_offset_fraction.median(),
            max_near_fraction=part.near_offset_fraction.max(),
            mean_defined_neurons=part.defined_neurons.mean(),
            above_simultaneous_reference=int(part.max_reference_fraction.le(.05).sum()),
            long_single_bout_trials=int(part.long_single_bout.sum()),
            long_above_reference=int(part.long_max_reference_fraction.le(.05).sum())))
    smoothing = []
    for width in [1, 2, 5, 10]:
        location = root / 'pooled_trials/by_outcome'
        if width != 5: location = location / f'rolling_{width}trials'
        for outcome in ['rewarded', 'omission']:
            with np.load(location / 'cache' / f'{outcome}_peak_timing.npz') as cache:
                z = cache['latency_s'][:, :, offset]
                fraction = (np.isfinite(z) & (abs(z) <= float(cfg.near_seconds) + 1e-10)).sum(0) / np.isfinite(z).sum(0)
                mapped = pd.Index(table.trial_index).get_indexer(cache['trial_index'])
                raw = table.near_offset_fraction.to_numpy()[mapped]
                smoothing.append(dict(window_trials=width,outcome=outcome,mean_near_fraction=fraction.mean(),
                    maximum_near_fraction=fraction.max(),spearman_with_one_trial=spearmanr(fraction,raw).statistic))
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'trial_near_offset_bands.csv', index=False)
    pd.DataFrame(summary).to_csv(output / 'condition_summary.csv', index=False)
    pd.DataFrame(smoothing).to_csv(output / 'smoothing_comparison.csv', index=False)
    tops = pd.concat([g.nlargest(10,'near_offset_fraction') for _,g in table.groupby('outcome')])
    tops.to_csv(output / 'strongest_bands.csv', index=False)
    order = pd.read_csv(root / 'variance_row_order.csv')
    rows = pd.Index(ids).get_indexer(order.id)
    plot(cfg, output, table, near[rows], defined[rows])
    OmegaConf.save(cfg, output / 'config.yaml')
    (output / 'methods.txt').write_text(
        f'Use single-trial cached peak latencies for all {len(ids)} units and {len(table)} included trials. '
        f'Near-offset = absolute peak latency <= {cfg.near_seconds:g} seconds. '
        'Denominator is neurons with a defined peak on that trial; also save fraction of all 318 units. '
        'No trial averaging. Existing 100-ms bins and Gaussian sigma 100 ms remain; multiple bouts '
        'within a trial were averaged before extracting its peak. At this binning the main included '
        'bin centers are -50 and +50 ms; contiguous plateau midpoints can also lie in the interval. '
        'This measures co-occurrence of estimated firing-rate peaks, not millisecond spike synchrony.\n'
        f'Reference: {cfg.shuffles} independent circular phase shifts of each neuron sequence within '
        'each choice/outcome condition; shift defined and near flags together. Preserve each unit '
        'condition-specific near-peak rate, missingness sequence and cyclic temporal structure; '
        'disrupt across-neuron alignment. Include zero among equally likely phases. Compute '
        'observed fractions among defined neurons for each shuffled trial. Standardize by each '
        'trial reference mean/SD, and use the maximum standardized value across all tested trials '
        'for a simultaneous 95% reference envelope. Add-one max_reference_fraction compares each '
        'observed standardized value with those shuffled maxima. These are exploratory references, '
        'not confirmatory significance claims: bands were noticed beforehand, stationarity is '
        'imperfect, and shared behavior/rate drift is intentionally disrupted by shifts.\n'
        'Bout metadata come from the prior source-timestamp audit, which verified all 545 onsets '
        'and offsets against lick contacts. Single-lick bouts have identical onset and offset. '
        f'Repeat the shift reference separately using only one-bout trials with duration >{cfg.long_bout_s:g} s, '
        'within condition. This excludes coincident onset/offset and within-trial bout averaging. '
        'The long-bout reference has a separately calibrated simultaneous envelope. Boundary '
        'sensitivity at 0.4/0.6-s bout-gap definitions is recorded for inspection.\n'
        'Comparisons across 1/2/5/10 trial averaging use existing within-outcome windows; their '
        'overlap can widen or merge bands. No causal, connectivity, or genuine periodicity claim.\n')
    print(pd.DataFrame(summary).round(4).to_string(index=False),flush=True)
    for outcome,g in table.groupby('outcome'):
        longg=g[g.long_single_bout]
        print(outcome,'mean',round(g.near_offset_fraction.mean(),3),'above reference',int(g.max_reference_fraction.le(.05).sum()),
              'long',len(longg),'long above',int(longg.long_max_reference_fraction.le(.05).sum()),
              'duration rho',round(spearmanr(g.near_offset_fraction,g.mean_duration_s).statistic,3),flush=True)
    print(tops[['outcome','pooled_trial','condition','near_offset_neurons','defined_neurons','near_offset_fraction',
                'mean_duration_s','single_lick_trial','max_reference_fraction','long_max_reference_fraction']].round(4).to_string(index=False))


def plot(cfg, output, table, near, defined):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig,axes=plt.subplots(3,2,figsize=(18,13),gridspec_kw={'height_ratios':[1.5,1,.65]})
    for column,outcome in enumerate(['rewarded','omission']):
        take=table.outcome.eq(outcome).to_numpy();part=table.loc[take];x=np.arange(1,len(part)+1)
        code=np.where(~defined[:,take],0,np.where(near[:,take],2,1))
        axes[0,column].imshow(code,aspect='auto',origin='upper',interpolation='nearest',
            cmap=ListedColormap(['#c8c8c8','#f7f7f7','#39ff14']),vmin=-.5,vmax=2.5,
            extent=[.5,len(part)+.5,len(near)+.5,.5])
        axes[0,column].set(title=f'{outcome.title()} · Single-trial near-offset peaks',ylabel='Original neuron rank',xticks=[])
        ax=axes[1,column]
        ax.fill_between(x,0,part.simultaneous_upper_95,color='#e5e5e5',label='Simultaneous 95% shift reference')
        ax.plot(x,part.reference_mean,color='#777',lw=1,label='Shift-reference mean')
        ax.plot(x,part.near_offset_fraction,color='#19983c',lw=1.2,label='Observed fraction')
        marked=part.max_reference_fraction.le(.05)
        ax.scatter(x[marked],part.loc[marked,'near_offset_fraction'],s=22,facecolors='none',edgecolors='#111',label='Above reference')
        single=part.single_lick_trial
        ax.scatter(x[single],part.loc[single,'near_offset_fraction'],marker='*',s=45,c='#e69f00',zorder=4,label='Single-lick bout')
        ax.set(xlim=(.5,len(part)+.5),ylim=(0,.43),ylabel='Fraction of defined neuron peaks',xticks=[])
        ax.legend(fontsize=8,frameon=False,loc='upper left',ncol=2)
        ax=axes[2,column]
        ax.scatter(x,part.mean_duration_s,s=10,color='#555')
        ax.scatter(x[single],part.loc[single,'mean_duration_s'],marker='*',s=35,c='#e69f00')
        ax.axhline(float(cfg.long_bout_s),ls='--',lw=.8,color='#888')
        ax.set(xlim=(.5,len(part)+.5),ylabel='Mean bout duration (s)',xlabel=f'{outcome.title()} trial (chronological)')
        for row in range(3):axes[row,column].spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · How many neurons peak close to lick-bout offset?',fontsize=20,y=.98)
    fig.text(.5,.943,'Green: peak within ±100 ms · White: other defined peak · Gray: undefined · No averaging across trials',ha='center',fontsize=11)
    fig.tight_layout(rect=[0,.02,1,.915]);fig.savefig(output/'near_offset_population_bands.png',dpi=int(cfg.dpi),facecolor='white');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,outcome in zip(axes,['rewarded','omission']):
        part=table[table.outcome.eq(outcome)&table.long_single_bout]
        ax.scatter(part.mean_duration_s,part.near_offset_fraction,s=25,c='#19983c',alpha=.75)
        marked=part.long_max_reference_fraction.le(.05)
        ax.scatter(part.loc[marked,'mean_duration_s'],part.loc[marked,'near_offset_fraction'],s=60,
                   facecolors='none',edgecolors='black',label='Above long-bout shift reference')
        ax.set(title=f'{outcome.title()} · {len(part)} trials',xlabel='Bout duration (s)',ylim=(0,.43))
        ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8,frameon=False)
    axes[0].set_ylabel('Fraction peaking within ±100 ms of offset')
    fig.suptitle('One bout per trial, duration >0.5 s · Onset and offset separated',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(output/'long_bout_near_offset_check.png',dpi=int(cfg.dpi),facecolor='white');plt.close(fig)
