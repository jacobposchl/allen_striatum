"""Fixed-cohort comparisons across licking context, recording time, and bouts."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.tuning.lick_context_tuning import CONDITIONS

COLORS={'outside':'#222222','trial_all':'#8a54a2','left_reward':'#2675ae','left_omission':'#79b9df',
        'right_reward':'#bf651e','right_omission':'#e9ae6f'}
LABELS={'outside':'Outside trials','trial_all':'All trial licking','left_reward':'Left · reward','left_omission':'Left · omission',
        'right_reward':'Right · reward','right_omission':'Right · omission'}


def plot_choice_outcome_grid(output, trials, units, cache, bounds, unit_id):
    """Compare outcomes horizontally and choices vertically using identical scales."""
    rows = np.flatnonzero(units.id.eq(unit_id))
    if len(rows) != 1:
        raise ValueError(f'Expected exactly one selected unit {unit_id}')
    unit = int(rows[0])
    centers = (cache['starts'] + cache['stops']) / 120
    half_step = np.median(np.diff(centers)) / 2
    lags = cache['lags']
    half_lag = np.median(np.diff(lags)) / 2
    extent = [centers[0] - half_step, centers[-1] + half_step,
              lags[0] - half_lag, lags[-1] + half_lag]
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#d5d5d5')
    with plt.rc_context({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), sharex=True, sharey=True)
        for row, side in enumerate(['left', 'right']):
            for col, outcome in enumerate(['reward', 'omission']):
                ax = axes[row, col]
                condition = CONDITIONS.index(f'{side}_{outcome}')
                values = cache['local'][1, condition, :, unit].T
                im = ax.imshow(values, origin='lower', aspect='auto', interpolation='nearest',
                               cmap=cmap, vmin=-.5, vmax=.5, extent=extent)
                ax.axhline(0, color='#242424', lw=1.2)
                count = int((trials.animal_response.eq(row) & trials.rewarded.eq(1 - col)).sum())
                ax.text(.98, .96, f'{count} trials', transform=ax.transAxes, ha='right', va='top',
                        fontsize=11, bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 3})
                ax.set(xlim=(0, bounds[-1, 1] / 60), ylim=(-1, 1),
                       xticks=[0, 15, 30, 45, 60, 75], yticks=[-1, -.5, 0, .5, 1])
                if row == 0:
                    ax.set_title(['REWARD', 'OMISSION'][col], fontsize=21, weight='bold', pad=14)
                if col == 0:
                    ax.set_ylabel(f'{side.upper()} CHOICE\n\nLag relative to licking (s)', fontsize=14)
                if row == 1:
                    ax.set_xlabel('Recording time (min)', fontsize=13)
        identity = units.iloc[unit]
        fig.suptitle(f'Unit {unit_id} · {identity.ccf_acronym} {identity.decoder_label.upper()} · December 10',
                     fontsize=19, y=.98)
        fig.subplots_adjust(left=.12, right=.88, top=.86, bottom=.16, wspace=.12, hspace=.18)
        color_axis = fig.add_axes([.91, .24, .018, .53])
        fig.colorbar(im, cax=color_axis, label='Adjusted correlation r', extend='both')
        fig.text(.12, .075, 'Above zero: neural activity follows licking.  Below zero: neural activity precedes licking.', fontsize=12)
        fig.text(.12, .035, 'Same axes and colors in all panels · gray = insufficient data · 10-minute windows, stepped every 5 minutes',
                 fontsize=11, color='#555555')
        path = output / f'choice_outcome_grid_unit{unit_id}.png'
        fig.savefig(path, dpi=200)
        plt.close(fig)
    print(f'Saved {path}')


def plot_choice_timeline(output, trials, units, cache, bounds, unit_id):
    """Show actual choices above the original, unchanged context-specific lag maps."""
    rows = np.flatnonzero(units.id.eq(unit_id))
    if len(rows) != 1:
        raise ValueError(f'Expected exactly one selected unit {unit_id}')
    unit = int(rows[0])
    fig, axes = plt.subplots(6, 1, figsize=(14, 14), sharex=True,
                             gridspec_kw={'height_ratios': [.7, .7, 1.6, 1.6, 1.6, 1.6]})
    for side, color, y in [(0, '#2675ae', 1), (1, '#bf651e', 0)]:
        part = trials.loc[trials.animal_response.eq(side)]
        axes[0].scatter(part.choice_time / 60, np.full(len(part), y), marker='|',
                        color=color, s=130, linewidths=1.2)
        axes[1].scatter(part.choice_time / 60, part.rewarded, marker='|',
                        color=color, s=130, linewidths=1.2)
    axes[0].set(yticks=[0, 1], yticklabels=['Right choice', 'Left choice'], ylim=(-.5, 1.5),
                title=f'Actual choice times · all {len(trials)} valid choice trials')
    axes[1].set(yticks=[0, 1], yticklabels=['Omission', 'Reward'], ylim=(-.5, 1.5),
                title='Outcome of each same trial · blue = left choice; orange = right choice')
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#dddddd')
    centers = (cache['starts'] + cache['stops']) / 120
    half_step = np.median(np.diff(centers)) / 2
    lags = cache['lags']
    half_lag = np.median(np.diff(lags)) / 2
    for ax, condition in zip(axes[2:], ['left_omission', 'right_omission', 'left_reward', 'right_reward']):
        c = CONDITIONS.index(condition)
        im = ax.imshow(cache['local'][1, c, :, unit].T, origin='lower', aspect='auto',
                       interpolation='nearest', cmap=cmap, vmin=-.5, vmax=.5,
                       extent=[centers[0] - half_step, centers[-1] + half_step,
                               lags[0] - half_lag, lags[-1] + half_lag])
        ax.axhline(0, color='black', lw=.8)
        ax.set(ylabel='Lag relative to licking (s)', title=f'Unit {unit_id} · {LABELS[condition]} trials')
        ax.set_facecolor('#f5f5f5')
    for ax in axes:
        ax.set_xlim(0, bounds[-1, 1] / 60)
        ax.set_xticks(np.arange(0, bounds[-1, 1] / 60, 5))
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes[:2]:
        ax.grid(axis='x', alpha=.15)
    axes[-1].set_xlabel('Recording time (min)')
    identity = units.iloc[unit]
    fig.suptitle(f'December 10 · Choices, outcomes, and unit {unit_id} lick-related timing\n'
                 f'{identity.ccf_acronym} · {identity.decoder_label.upper()} · same correlation scale in all four maps', fontsize=16)
    fig.subplots_adjust(left=.12, right=.9, top=.91, bottom=.085, hspace=.58)
    color_axis = fig.add_axes([.92, .14, .015, .51])
    fig.colorbar(im, cax=color_axis, label='Adjusted Pearson r')
    fig.text(.12, .025, 'Top two rows: one tick per trial, both placed at its choice time; the outcome row labels that trial rather than a separate event time.\n'
             'Lag maps: 10-min windows every 5 min; gray = insufficient support. Positive lag = neural activity follows licking; zero is not the cue.\n'
             'Correlations use combined-spout lick rate within each trial type; profiles include cue, outcome, and movement contributions.', fontsize=9)
    figure_path = output / f'choice_outcome_timeline_and_unit{unit_id}.png'
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)
    counts = []
    for start, stop in [(0, 15), (15, 30), (30, 40), (40, 50), (50, 60), (60, bounds[-1, 1] / 60)]:
        # Cue times match the time grouping used to define task contexts.
        part = trials.loc[trials.goCue_start_time.ge(start * 60) & trials.goCue_start_time.lt(stop * 60)]
        counts.append(dict(start_min=start, stop_min=stop, left_choices=int(part.animal_response.eq(0).sum()),
                           right_choices=int(part.animal_response.eq(1).sum()),
                           left_rewards=int((part.animal_response.eq(0) & part.rewarded.eq(1)).sum()),
                           right_rewards=int((part.animal_response.eq(1) & part.rewarded.eq(1)).sum()),
                           left_omissions=int((part.animal_response.eq(0) & part.rewarded.eq(0)).sum()),
                           right_omissions=int((part.animal_response.eq(1) & part.rewarded.eq(0)).sum())))
    counts = pd.DataFrame(counts)
    counts.to_csv(output / 'choice_counts_by_period.csv', index=False)
    print(counts.to_string(index=False))
    print(f'Saved {figure_path}')


def finite_mean(values,axis):
    n=np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)


def plot(output,units,full,local,lags,starts,stops,bouts,peri,matched_reference,matched_outside,matched_trial,scale,group_scores):
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#dddddd')
    npre=int(units.association_group.eq('pre').sum())
    support=pd.read_csv(output/'context_support.csv').query('window==-1').set_index('context')
    fig,axes=plt.subplots(1,len(CONDITIONS),figsize=(17,8),sharey=True,layout='constrained')
    for c,(ax,name) in enumerate(zip(axes,CONDITIONS)):
        im=ax.imshow(full[1,c],aspect='auto',cmap=cmap,vmin=-.5,vmax=.5,
                     extent=[lags[0]-.025,lags[-1]+.025,len(units),0],interpolation='nearest')
        ax.axvline(0,color='black',lw=.7);ax.axhline(npre,color='black',lw=1)
        ax.set(title=f'{LABELS[name]}\n{int(support.loc[name,"lick_contacts"])} contacts',xlabel='Lag (s)')
        curve=full[1,c]
        for u in range(len(units)):
            if np.isfinite(curve[u]).any():
                peak=np.nanargmax(abs(curve[u]))
                if abs(curve[u,peak])>=.1:ax.scatter(lags[peak],u+.5,s=12,facecolor='none',edgecolor='black')
    axes[0].set_yticks(np.arange(len(units))+.5,[f'{u.id} · {u.ccf_acronym}' for u in units.itertuples()],fontsize=9)
    axes[0].set_ylabel(f'Fixed units: first {npre} pre-lick, remaining {len(units)-npre} post-lick\nSelected outside cue windows; same order in every panel')
    fig.colorbar(im,ax=axes,label='Pearson r after 30-s block centering',fraction=.015,extend='both')
    fig.suptitle('Does the same neuron retain its lick-related timing during trials?\nNegative lag = neural lead; circles mark |r| ≥0.1 peaks; trial profiles can include cue and reward responses',fontsize=14)
    fig.savefig(output/'fixed_units_context_lags.png',dpi=180);plt.close(fig)

    # Remove each event/unit's window mean only for response-shape displays.
    shape=(peri-peri.mean(2,keepdims=True))/scale[None,:,None]
    outside_shape=(matched_outside-matched_outside.mean(2,keepdims=True))/scale[None,:,None]
    trial_shape=(matched_trial-matched_trial.mean(2,keepdims=True))/scale[None,:,None]
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,layout='constrained')
    for row,group in enumerate(['pre','post']):
        ids=units.association_group.eq(group).to_numpy()
        for values,label,color in [(outside_shape,'Outside bout onset','#222222'),(trial_shape,'Nearby same-spout trial bouts','#8a54a2')]:
            axes[row,0].plot(lags,values[:,ids].mean((0,1)),color=color,lw=2,label=label)
        for condition in CONDITIONS[2:]:
            m=bouts.context.eq(condition).to_numpy()
            axes[row,1].plot(lags,shape[m][:,ids].mean((0,1)),color=COLORS[condition],lw=2,
                              ls='--' if 'omission' in condition else '-',label=f'{LABELS[condition]} (n={m.sum()})')
        axes[row,0].set_ylabel(f'{group.capitalize()}-lick group · n={ids.sum()} units\nCentered firing / unit SD')
        for ax in axes[row]:
            ax.axvline(0,color='gray',lw=.8);ax.axhline(0,color='gray',lw=.6);ax.grid(alpha=.15);ax.legend(fontsize=8)
    axes[0,0].set_title(f'Local comparison: {len(matched_reference)} outside onsets\nUp to 5 same-spout trial bouts within ±5 min per onset')
    axes[0,1].set_title('All eligible trial bout onsets by choice/outcome\nFirst new bout per trial; not time-matched across outcomes')
    for ax in axes[-1]:ax.set_xlabel('Time from lick-bout onset (s)')
    fig.suptitle('How the fixed pre/post groups are recruited around licking onset\nEach onset/unit centered over ±1 s; these traces describe timing shape, not absolute rate',fontsize=14)
    fig.savefig(output/'matched_bout_group_responses.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True,layout='constrained')
    extent=[(starts[0]+stops[0])/120-2.5,(starts[-1]+stops[-1])/120+2.5,lags[0]-.025,lags[-1]+.025]
    for row,group in enumerate(['pre','post']):
        ids=np.flatnonzero(units.association_group.eq(group))
        for col,context in enumerate(['outside','trial_all']):
            c=CONDITIONS.index(context);values=finite_mean(local[1,c][:,ids],axis=1).T
            im=axes[row,col].imshow(values,origin='lower',aspect='auto',extent=extent,cmap=cmap,vmin=-.25,vmax=.25,interpolation='nearest')
            axes[row,col].axhline(0,color='black',lw=.7)
            axes[row,col].set(title=f'{group.capitalize()}-lick group · {LABELS[context]}',xlabel='Recording time (min)',ylabel='Lag (s)')
    fig.colorbar(im,ax=axes,label='Mean adjusted r across fixed units',fraction=.025,extend='both')
    fig.suptitle('Does context-dependent tuning occur throughout the session?\n10-minute windows every 5 min; gray = insufficient support or undefined correlation',fontsize=14)
    fig.savefig(output/'local_context_lag_maps.png',dpi=180);plt.close(fig)

    trial_mask=bouts.first_in_trial.to_numpy();indices=np.flatnonzero(trial_mask)
    fig,axes=plt.subplots(1,3,figsize=(12,12),gridspec_kw={'width_ratios':[1,1,.12]},sharey=True,layout='constrained')
    for col,group in enumerate(['pre','post']):
        ids=units.association_group.eq(group).to_numpy()
        values=shape[indices][:,ids].mean(1)
        im=axes[col].imshow(values,aspect='auto',cmap=cmap,vmin=-1,vmax=1,
                            extent=[lags[0]-.025,lags[-1]+.025,len(indices),0],interpolation='nearest')
        axes[col].axvline(0,color='black',lw=.7);axes[col].set(title=group.capitalize()+'-lick group',xlabel='Time from bout onset (s)')
    tick_ids=np.linspace(0,len(indices)-1,10).astype(int)
    axes[0].set_yticks(tick_ids+.5,[f'{bouts.time_s.iloc[indices[j]]/60:.1f}' for j in tick_ids])
    axes[0].set_ylabel('Individual trial bouts, chronological order\nTick labels: recording time (min)')
    from matplotlib.colors import to_rgb
    colors=np.array([to_rgb(COLORS[bouts.context.iloc[i]]) for i in indices])[:,None,:]
    axes[2].imshow(colors,aspect='auto',extent=[0,1,len(indices),0]);axes[2].set_xticks([]);axes[2].set_title('Choice /\noutcome',fontsize=9)
    fig.colorbar(im,ax=axes[:2],fraction=.025,label='Centered firing / unit SD',extend='both')
    fig.suptitle('Individual trials can recruit the same groups differently\nFirst new licking bout in each eligible trial; no held-out filtering',fontsize=14)
    fig.savefig(output/'individual_trial_group_responses.png',dpi=180);plt.close(fig)

    # Per-unit matched contrasts make group averages inspectable.
    early=(lags>=-.9)&(lags<=-.2);late=(lags>=.2)&(lags<=.9)
    out=(matched_outside[:,:,late].mean(2)-matched_outside[:,:,early].mean(2))/scale[None]
    trial=(matched_trial[:,:,late].mean(2)-matched_trial[:,:,early].mean(2))/scale[None]
    records=[]
    for u in range(len(units)):
        records.append(dict(unit_index=u,unit_id=units.id.iloc[u],group=units.association_group.iloc[u],
                            outside_post_minus_pre=float(out[:,u].mean()),matched_trial_post_minus_pre=float(trial[:,u].mean()),
                            difference=float((trial[:,u]-out[:,u]).mean())))
    pd.DataFrame(records).to_csv(output/'matched_unit_timing.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,7),layout='constrained')
    for group,color in [('pre','#326f9b'),('post','#b16727')]:
        m=units.association_group.eq(group).to_numpy();xx=out[:,m].mean(0);yy=trial[:,m].mean(0)
        ax.scatter(xx,yy,c=color,label=group+'-lick units')
        for x,y,uid in zip(xx,yy,units.loc[m,'id']):ax.annotate(str(uid),(x,y),fontsize=8,xytext=(3,3),textcoords='offset points')
    limits=np.r_[out.mean(0),trial.mean(0)];low,high=float(limits.min()),float(limits.max())
    ax.plot([low,high],[low,high],color='gray',ls='--');ax.axhline(0,color='gray',lw=.6);ax.axvline(0,color='gray',lw=.6)
    ax.set(xlabel='Outside bouts: post − pre firing / unit SD',ylabel='Nearby trial bouts: post − pre firing / unit SD',
           title='Does each unit shift its activity toward before or after onset?\nEqual weight per matched outside bout; labels are unit IDs')
    ax.legend();ax.grid(alpha=.15)
    fig.savefig(output/'matched_individual_unit_timing.png',dpi=180);plt.close(fig)

    # Concrete examples accompany the complete fixed-cohort displays above.
    available=set(units.id.astype(int))
    if {281,229,342,159}.issubset(available):
        fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
        for ax,uid,title in zip(axes[0],[281,229,342],['Lead-to-follow example','Timing moves toward the lick','Association largely absent during trials']):
            u=int(np.flatnonzero(units.id.to_numpy()==uid)[0])
            for c in [0,1]:ax.plot(lags,full[1,c,u],lw=2,color=COLORS[CONDITIONS[c]],label=LABELS[CONDITIONS[c]])
            ax.axvline(0,color='gray',lw=.7);ax.axhline(0,color='gray',lw=.7)
            ax.set(title=f'CP unit {uid}\n{title}',xlabel='Lag (s)',ylabel='Adjusted Pearson r')
            ax.legend(fontsize=8);ax.grid(alpha=.15)
        u=int(np.flatnonzero(units.id.to_numpy()==159)[0])
        for c in [0,3,5]:axes[1,0].plot(lags,full[1,c,u],lw=2,color=COLORS[CONDITIONS[c]],label=LABELS[CONDITIONS[c]])
        axes[1,0].axvline(0,color='gray',lw=.7);axes[1,0].axhline(0,color='gray',lw=.7)
        axes[1,0].set(title='ACB unit 159\nDifferent timing on left/right omissions',xlabel='Lag (s)',ylabel='Adjusted Pearson r')
        axes[1,0].legend(fontsize=8);axes[1,0].grid(alpha=.15)
        for ax,c in zip(axes[1,1:],[3,5]):
            im=ax.imshow(local[1,c,:,u].T,origin='lower',aspect='auto',extent=extent,cmap=cmap,vmin=-.5,vmax=.5,interpolation='nearest')
            ax.axhline(0,color='black',lw=.7)
            ax.set(title=f'Unit 159 · {LABELS[CONDITIONS[c]]}\nTiming differences can change over the session',xlabel='Recording time (min)',ylabel='Lag (s)')
        fig.colorbar(im,ax=axes[1,1:],label='Adjusted r',fraction=.03,extend='both')
        fig.suptitle('Selected examples from the fixed outside-trial cohort\nNegative lag = neural lead; task-related profiles also contain cue/reward/movement contributions',fontsize=15)
        fig.savefig(output/'concrete_context_examples.png',dpi=180);plt.close(fig)
