"""Audit pre-bout baseline variability and its overlap with task events."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
import numpy as np
import pandas as pd
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import read_trials
from src.experiments.tuning.condition_bout_response_timing import CONDITIONS


def run(cfg):
    if (cfg.baseline_start_s, cfg.baseline_stop_s, cfg.response_stop_s, cfg.smooth_sigma_s) != (-2, -.5, 3, .04):
        raise ValueError('This audit compares the established −2 to −0.5 s baseline with a +0.5 s endpoint')
    source=resolve(cfg.source)
    output=resolve(cfg.output)/'baseline_audit'
    trials=pd.read_csv(resolve(cfg.output)/'trials.csv')
    events=pd.read_csv(source/'psth_bout_events.csv')
    units=pd.read_csv(source/'units.csv')
    with Recording(cfg.recording) as r:
     origin=float(r.info['origin_s'])
     bounds=r.intervals('behavior')-origin
     valid=np.zeros(len(events),bool)
     for a,b in bounds:valid|=(events.onset_s-2>=a)&(events.onset_s+3.16<=b)
     events=events.loc[valid].copy().reset_index(drop=True)
     audit=read_trials(r,origin)
     lick=np.sort(np.r_[r.events('left_lick'),r.events('right_lick')])-origin
     lookup=pd.Index(trials.trial_index).get_indexer(events.trial_index)
     assert (lookup>=0).all()
     np.testing.assert_array_equal(np.bincount(lookup),trials.bouts)
     task=audit[['goCue_start_time','stop_time']].dropna().to_numpy()
     records=[]
     rates=[]
     for name,end in [('minus0p5',-.5),('plus0p5',.5)]:
      windows=events.onset_s.to_numpy()[:,None]+[-2,end]
      duration=end+2
      frame=events.copy()
      frame['window']=name
      frame['cue_relative_end_s']=windows[:,1]-audit.loc[events.trial_index,'goCue_start_time'].to_numpy()
      frame['postcue_overlap_s']=np.maximum(0,np.minimum(windows[:,1,None],task[:,1])-np.maximum(windows[:,0,None],task[:,0])).sum(axis=1)
      frame['lick_count']=np.diff(np.searchsorted(lick,windows,side='left'),axis=1).ravel()
      frame['entirely_precue']=frame.cue_relative_end_s<=0
      records.append(frame)
      trial_rates=np.zeros((len(trials),len(units)))
      for u,row in enumerate(units.source_unit_row):
       spikes=r.spikes(int(row))-origin
       count=np.diff(np.searchsorted(spikes,windows,side='left'),axis=1).ravel()
       np.add.at(trial_rates[:,u],lookup,count/duration)
      trial_rates/=trials.bouts.to_numpy()[:,None]
      rates.append(trial_rates)
     # A paired check of early and late halves of the current baseline.
     halves=[]
     for lo,hi in [(-2,-1.25),(-1.25,-.5)]:
      windows=events.onset_s.to_numpy()[:,None]+[lo,hi]
      values=np.zeros((len(trials),len(units)))
      for u,row in enumerate(units.source_unit_row):
       spikes=r.spikes(int(row))-origin
       count=np.diff(np.searchsorted(spikes,windows,side='left'),axis=1).ravel()
       np.add.at(values[:,u],lookup,count/(hi-lo))
      values/=trials.bouts.to_numpy()[:,None]
      halves.append(values)

    np.testing.assert_allclose((halves[0]+halves[1])/2, rates[0], atol=1e-10)
    assert np.isfinite(rates).all() and (np.array(rates)>=0).all()
    output.mkdir(exist_ok=True)
    event_audit=pd.concat(records, ignore_index=True)
    event_audit.to_csv(output/'baseline_event_audit.csv',index=False)
    summary=[]
    for w,name in enumerate(['minus0p5','plus0p5']):
        for condition in CONDITIONS:
            selected=trials.condition.eq(condition)
            x=rates[w][selected]
            means=x.mean(axis=0)
            sd=x.std(axis=0,ddof=1)
            frame=pd.DataFrame(dict(unit_id=units.id,condition=condition,window=name,
                mean_hz=means,trial_sd_hz=sd,zero_trial_fraction=(x==0).mean(axis=0)))
            if w==0:
                frame['early_half_mean_hz']=halves[0][selected].mean(axis=0)
                frame['late_half_mean_hz']=halves[1][selected].mean(axis=0)
            summary.append(frame)
    summary=pd.concat(summary,ignore_index=True)
    summary.to_csv(output/'baseline_neuron_summary.csv',index=False)
    behavior=event_audit.groupby(['window','condition']).agg(
        bouts=('event_index','size'),entirely_precue_fraction=('entirely_precue','mean'),
        postcue_overlap_fraction=('postcue_overlap_s',lambda x:(x>1e-8).mean()),
        lick_fraction=('lick_count',lambda x:(x>0).mean()))
    behavior.to_csv(output/'baseline_window_summary.csv')
    print(behavior.to_string())
    order_rows=pd.read_csv(resolve(cfg.reference)/'row_order.csv').sort_values('row_rank')
    order=pd.Index(units.id).get_indexer(order_rows.id)
    assert (order>=0).all() and len(np.unique(order))==len(units)
    plot_rates(rates[0], trials, order, output)
    plot_neuron_traces(rates[0], trials, output)
    plot_count_patterns(rates[0], trials, units.id.to_numpy(), output)
    plot_variability(summary.loc[summary.window.eq('minus0p5')], output)
    print(output)


def plot_rates(rates, trials, order, output):
    plt.rcParams.update({'font.size':13,'axes.titlesize':17})
    fig,axes=plt.subplots(2,2,figsize=(14,9),sharey=True)
    smoothed=[]
    for condition in CONDITIONS:
        values=rates[trials.condition.eq(condition)]
        smoothed.append(np.stack([values[i-2:i+3].mean(axis=0) for i in range(2,len(values)-2)]).T)
    upper=max(float(x.max()) for x in smoothed)
    norm=FuncNorm((np.log1p,np.expm1),vmin=0,vmax=upper)
    for condition,values,ax in zip(CONDITIONS,smoothed,axes.ravel()):
        image=ax.imshow(values[order],aspect='auto',interpolation='nearest',cmap='viridis',norm=norm,
                        extent=[2.5,values.shape[1]+2.5,len(order)+.5,.5])
        ax.set(title=condition.replace('_',' · ').upper(),yticks=[])
        ax.set_xticks(np.r_[3,np.arange(25,values.shape[1]+3,25)])
    fig.subplots_adjust(left=.065,right=.86,bottom=.12,top=.82,hspace=.24,wspace=.14)
    fig.suptitle('Baseline firing across trials',fontsize=25,y=.98)
    fig.text(.465,.915,'−2 to −0.5 s before bout onset · Five-trial means · Same neuron order as timing panels',ha='center',fontsize=13)
    fig.supylabel('Neurons',x=.015,y=.47,fontsize=20)
    fig.supxlabel('Trial within condition (chronological)',x=.465,y=.035,fontsize=19)
    cax=fig.add_axes([.90,.23,.018,.49])
    bar=fig.colorbar(image,cax=cax,ticks=[x for x in [0,.5,1,2,5,10,20,50,100] if x<=upper])
    bar.set_label('Baseline firing rate (Hz; log1p color scale)',fontsize=15,labelpad=12)
    fig.savefig(output/'baseline_firing_across_trials.png',dpi=180)
    plt.close(fig)


def plot_variability(summary, output):
    fig,axes=plt.subplots(2,2,figsize=(12,9),sharex=True,sharey=True)
    upper=max(summary.mean_hz.max(),summary.trial_sd_hz.max())*1.1
    for condition,ax in zip(CONDITIONS,axes.ravel()):
        part=summary.loc[summary.condition.eq(condition)]
        ax.scatter(part.mean_hz,part.trial_sd_hz,c=part.zero_trial_fraction,
                   cmap='magma',vmin=0,vmax=1,s=22,alpha=.85,edgecolors='none')
        ax.set(title=condition.replace('_',' · ').upper(),xscale='symlog',yscale='symlog',
               xlim=(-.03,upper),ylim=(-.03,upper))
        ax.set_xscale('symlog',linthresh=.2)
        ax.set_yscale('symlog',linthresh=.2)
        ticks=[0,.2,1,5,20,100]
        ticks=[x for x in ticks if x<upper]
        ax.set_xticks(ticks,labels=[f'{x:g}' for x in ticks])
        ax.set_yticks(ticks,labels=[f'{x:g}' for x in ticks])
        ax.text(.04,.95,f'Median rate: {part.mean_hz.median():.2f} Hz\nMedian zero-trial fraction: {part.zero_trial_fraction.median():.0%}',
                transform=ax.transAxes,ha='left',va='top',fontsize=11)
        ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(left=.10,right=.85,bottom=.13,top=.82,hspace=.25,wspace=.15)
    fig.suptitle('How variable is each neuron’s baseline estimate?',fontsize=22,y=.98)
    fig.text(.475,.915,'−2 to −0.5 s before bout onset · Each dot is one neuron · Individual trials',ha='center',fontsize=13)
    fig.supxlabel('Mean baseline firing rate across trials (Hz)',x=.475,y=.035,fontsize=17)
    fig.supylabel('Across-trial standard deviation (Hz)',x=.02,y=.47,fontsize=17)
    cax=fig.add_axes([.90,.25,.02,.45])
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='magma'),cax=cax)
    bar.set_label('Fraction of trials with zero baseline spikes',fontsize=13)
    fig.savefig(output/'baseline_rate_variability.png',dpi=180)
    plt.close(fig)


def plot_neuron_traces(rates, trials, output):
    """Show each neuron's baseline trajectory with a shared zero-preserving scale."""
    plt.rcParams.update({'font.size': 14, 'axes.titlesize': 19})
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharey=True)
    # Arbitrary fixed colors aid tracking; they do not encode neuron groups.
    colors = plt.get_cmap('turbo')(np.linspace(.03, .97, rates.shape[1]))
    colors = colors[np.random.default_rng(0).permutation(rates.shape[1])]
    maximum = 0.
    for condition, ax in zip(CONDITIONS, axes.ravel()):
        values = rates[trials.condition.eq(condition)]
        trial_numbers = np.arange(1, len(values)+1)
        assert np.isfinite(values).all()
        maximum = max(maximum, float(values.max()))
        for unit_index in range(rates.shape[1]):
            ax.plot(trial_numbers, values[:, unit_index], color=colors[unit_index],
                    linewidth=.75, alpha=.55)
        assert len(ax.lines) == rates.shape[1]
        ax.set(title=condition.replace('_', ' · ').upper(),
               xlim=(trial_numbers[0], trial_numbers[-1]))
        ax.set_yscale('symlog', linthresh=.1, linscale=.5)
        ax.set_xticks(np.r_[1, np.arange(25, trial_numbers[-1]+1, 25)])
        ax.grid(axis='y', which='major', color='#dddddd', linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    ticks = [0, .1, .3, 1, 3, 10, 30, 100]
    ticks = [value for value in ticks if value <= maximum*1.1]
    axes[0, 0].set_ylim(-.003, maximum*1.15)
    axes[0, 0].set_yticks(ticks, labels=[f'{value:g}' for value in ticks])
    fig.subplots_adjust(left=.08, right=.98, bottom=.13, top=.81,
                        hspace=.26, wspace=.12)
    fig.suptitle('Baseline firing trajectories of individual neurons', fontsize=26, y=.98)
    fig.text(.53, .925, '−2 to −0.5 s before bout onset · Individual trials · No across-trial averaging · 318 neurons per panel',
             ha='center', fontsize=15)
    fig.text(.53, .88, 'Colors fixed across panels; no clustering · Log scale above 0.1 Hz; linear near zero',
             ha='center', fontsize=13, color='#444444')
    fig.supylabel('Baseline firing rate (Hz)', x=.018, y=.47, fontsize=21)
    fig.supxlabel('Trial within condition (chronological)', x=.53, y=.035, fontsize=21)
    path = output / 'baseline_neuron_trajectories_single_trial.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path)


def plot_count_patterns(rates, trials, unit_ids, output):
    """Describe count distributions without forcing neurons into fitted clusters."""
    condition_counts = []
    tables = []
    for condition in CONDITIONS:
        values = rates[trials.condition.eq(condition) & trials.bouts.eq(1)] * 1.5
        np.testing.assert_allclose(values, np.rint(values), atol=1e-10)
        counts = np.rint(values).astype(int)
        condition_counts.append(counts)
        silent = counts == 0
        zero_count = silent.sum(axis=0)
        mean = counts.mean(axis=0)
        expected_switches = 2 * zero_count * (len(counts)-zero_count) / len(counts)
        switches = (silent[1:] != silent[:-1]).sum(axis=0)
        ratio = np.divide(switches, expected_switches,
                          out=np.full(mean.shape, np.nan), where=expected_switches > 0)
        frame = pd.DataFrame(dict(unit_id=unit_ids, condition=condition,
            trials=len(counts), mean_rate_hz=mean/1.5,
            minimum_spikes=counts.min(axis=0), maximum_spikes=counts.max(axis=0),
            zero_trial_fraction=silent.mean(axis=0),
            stationary_poisson_zero_fraction=np.exp(-mean),
            observed_switches=switches, random_order_expected_switches=expected_switches,
            observed_to_expected_switch_ratio=ratio))
        tables.append(frame)
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(output/'baseline_count_patterns.csv', index=False)
    # One common order based on equally weighted condition means.
    order = np.argsort(np.array([x.mean(axis=0) for x in condition_counts]).mean(axis=0), kind='stable')
    labels = ['0 spikes', '1 spike', '2 spikes', '3–5 spikes', '6–14 spikes', '15+ spikes']
    colors = ['#dedede', '#b3d5ed', '#4c9ac8', '#56a56c', '#d8a13c', '#855fa2']
    plt.rcParams.update({'font.size':13, 'axes.titlesize':18})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    for condition, counts, ax in zip(CONDITIONS, condition_counts, axes.ravel()):
        categories = np.digitize(counts, [1, 2, 3, 6, 15])
        proportions = np.array([(categories == k).mean(axis=0) for k in range(6)])[:, order]
        np.testing.assert_allclose(proportions.sum(axis=0), 1)
        bottom = np.zeros(len(order))
        for label, color, fraction in zip(labels, colors, proportions):
            ax.bar(np.arange(1,len(order)+1), fraction*100, bottom=bottom*100,
                   width=1, color=color, linewidth=0, label=label)
            bottom += fraction
        ax.set(title=condition.replace('_', ' · ').upper(), ylim=(0,100), xlim=(.5,len(order)+.5))
        ax.set_xticks([1, 100, 200, 318])
        ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(left=.08,right=.98,bottom=.12,top=.79,hspace=.25,wspace=.12)
    fig.suptitle('Each neuron’s distribution of baseline spike counts',fontsize=24,y=.98)
    fig.text(.53,.92,'−2 to −0.5 s · Single-bout trials only · Same neuron ordering across panels',ha='center',fontsize=14)
    handles, legends = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legends,loc='upper center',bbox_to_anchor=(.53,.88),ncol=6,frameon=False,fontsize=12)
    fig.supylabel('Trials (%)',x=.02,y=.455,fontsize=20)
    fig.supxlabel('Neurons ordered by mean baseline rate (low → high)',x=.53,y=.025,fontsize=18)
    fig.savefig(output/'baseline_count_distributions.png',dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2,2,figsize=(12,9),sharex=True,sharey=True)
    maximum = summary.mean_rate_hz.max()*1.1
    grid = np.r_[0,np.geomspace(.001,maximum,500)]
    for condition, ax in zip(CONDITIONS,axes.ravel()):
        part=summary.loc[summary.condition.eq(condition)]
        ax.plot(grid,100*np.exp(-1.5*grid),color='#a32b32',lw=2,
                label='Constant-rate Poisson reference')
        ax.scatter(part.mean_rate_hz,100*part.zero_trial_fraction,s=18,alpha=.65,
                   color='#266b96',edgecolor='none',label='Observed neuron')
        ax.set(title=condition.replace('_',' · ').upper(),ylim=(-2,102),xlim=(-.002,maximum))
        ax.set_xscale('symlog',linthresh=.05,linscale=.5)
        ticks=[0,.05,.2,1,5,20]
        ax.set_xticks(ticks,labels=[f'{x:g}' for x in ticks])
        ax.spines[['top','right']].set_visible(False)
    handles,legends=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legends,loc='upper center',bbox_to_anchor=(.53,.9),ncol=2,frameon=False)
    fig.subplots_adjust(left=.09,right=.98,bottom=.13,top=.80,hspace=.25,wspace=.12)
    fig.suptitle('How often is each neuron silent during baseline?',fontsize=22,y=.98)
    fig.text(.53,.93,'Single-bout trials · Reference uses each neuron’s mean rate; no significance test',ha='center',fontsize=12)
    fig.supylabel('Trials with zero baseline spikes (%)',x=.015,y=.46,fontsize=17)
    fig.supxlabel('Mean baseline firing rate (Hz; log scale above 0.05 Hz)',x=.53,y=.025,fontsize=16)
    fig.savefig(output/'baseline_zero_fraction_reference.png',dpi=180)
    plt.close(fig)
    for condition, counts in zip(CONDITIONS,condition_counts):
        minimum, maximum=counts.min(axis=0),counts.max(axis=0)
        print(condition, dict(trials=len(counts),always_zero=int((maximum==0).sum()),
              zero_and_nonzero=int(((minimum==0)&(maximum>0)).sum()),
              always_nonzero=int((minimum>0).sum())))
