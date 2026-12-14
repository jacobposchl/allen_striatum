"""Figures linking bout-offset responses to outcome decoding."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_population(metrics,result,splits,output,association):
    fig,axes=plt.subplots(2,3,figsize=(15,10))
    labels={'shape_distance':'Reward–omission shape difference',
            'separation_hz2':'Noise-corrected response separation',
            'peak_gap_s':'Reward–omission peak-lag separation'}
    for row,side in enumerate(['Left','Right']):
        for col,feature in enumerate(labels):
            ax=axes[row,col]
            stats=result.loc[result.choice.eq(side)&result.feature.eq(feature)&result.target.eq('individual_auc')&result.adjusted].iloc[0]
            r,nu,nobs,part=association(metrics.loc[metrics.choice.eq(side)],feature,'individual_auc',True)
            if part is not None:
                ax.scatter(part.x_residual,part.y_residual,s=7,alpha=.18,color='#356d9c',rasterized=True)
                fit=np.polyfit(part.x_residual,part.y_residual,1)
                x=np.array([part.x_residual.quantile(.01),part.x_residual.quantile(.99)])
                ax.plot(x,np.polyval(fit,x),color='#9f355e',lw=2)
            split=splits.loc[splits.choice.eq(side)&splits.feature.eq(feature)&splits.target.eq('individual_auc'),'r']
            ax.set(title=f'{side} · r={r:.2f} [{stats.ci_low:.2f}, {stats.ci_high:.2f}]\n{nu} neurons; disjoint-trial median r={split.median():.2f}',
                   xlabel=labels[feature]+'\n(adjusted within-neuron changes)',ylabel='Outcome AUC\n(adjusted within-neuron changes)')
            ax.axhline(0,color='gray',lw=.6,alpha=.4);ax.axvline(0,color='gray',lw=.6,alpha=.4)
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Do bout-offset response changes track outcome decoding?',fontsize=18)
    fig.tight_layout(rect=(0,.13,1,.93),h_pad=2,w_pad=2)
    fig.text(.03,.025,'Each point is a neuron × held-out block. Adjusted for unit/block effects, firing rate, trial support, bout duration, and window coverage.\n'
             'Intervals: condition-stratified trial-block bootstrap, conditional on the existing decoders. Exploratory comparisons.\n'
             'Disjoint-trial sensitivity estimates responses and decoding on separate trial subsets; it has less trial support.\n'
             'Positive association means greater reward–omission response separation accompanies better outcome decoding.',fontsize=10)
    fig.savefig(output/'offset_decoding_associations.png',dpi=180);plt.close(fig)


def plot_examples(metrics,profiles,data,bootstrap,examples,output):
    for unit_id in examples:
        j=int(np.flatnonzero(data['units'].id.to_numpy()==unit_id)[0])
        annotation=data['units'].iloc[j]
        frame=metrics.loc[metrics.unit_id.eq(unit_id)]
        boot=bootstrap.loc[bootstrap.unit_id.eq(unit_id)]
        fig=plt.figure(figsize=(16,14))
        grid=fig.add_gridspec(4,2,height_ratios=[1.25,1,1,1],hspace=.65,wspace=.25)
        for col,side in enumerate(['Left','Right']):
            sub=grid[0,col].subgridspec(1,5,wspace=.15)
            part=frame.loc[frame.choice.eq(side)].set_index('block').reindex(range(1,6))
            means=[profiles[(col,b)][:,j] for b in range(1,6) if (col,b) in profiles]
            maximum=max([float(np.nanmax(v)) for v in means if np.isfinite(v).any()]+[1])
            for b in range(1,6):
                ax=fig.add_subplot(sub[0,b-1])
                value=profiles.get((col,b))
                valid=(part.loc[b,'tuning_reward_trials']>=5 and part.loc[b,'tuning_omission_trials']>=5)
                if value is not None and valid:
                    for outcome,color,label in [(0,'#e69f00','Omission'),(1,'#009e73','Reward')]:
                        ax.plot(data['times'],value[outcome,j],color=color,lw=1.8,label=label)
                    ax.set_title(f'B{b}\n{part.loc[b,"center_minute"]:.0f} min',fontsize=10)
                else:
                    ax.set_facecolor('#eeeeee');ax.set_title(f'B{b}\ninsufficient',fontsize=9)
                ax.axvline(0,color='gray',ls=':',lw=.8)
                ax.set(xlim=(-.5,.5),ylim=(0,maximum*1.08),xticks=[-.5,0,.5])
                ax.tick_params(labelsize=8)
                ax.spines[['top','right']].set_visible(False)
                if b==1:ax.set_ylabel(f'{side} choice\nFiring rate (Hz)')
                else:ax.set_yticklabels([])
                if b==3:ax.set_xlabel('Time from bout offset (s)')
            for row,fields,ylabel in [(1,['reward_peak_s','omission_peak_s'],'Peak time relative to offset (s)'),
                                     (2,['separation_hz2'],'Noise-corrected response separation (Hz²)'),
                                     (3,['individual_auc'],'Held-out outcome AUC')]:
                ax=fig.add_subplot(grid[row,col]);x=np.arange(1,6)
                for field in fields:
                    color={'reward_peak_s':'#009e73','omission_peak_s':'#e69f00','separation_hz2':'#8d4d9b','individual_auc':'#2868a2'}[field]
                    name={'reward_peak_s':'Reward','omission_peak_s':'Omission','separation_hz2':'Response separation','individual_auc':'Unit embedding'}[field]
                    ax.plot(x,part[field],'o-',color=color,label=name)
                    sample=boot.loc[boot.choice.eq(side)]
                    bounds=sample.groupby('block')[field].quantile([.025,.975]).unstack().reindex(range(1,6))
                    if len(bounds.columns)==2:ax.fill_between(x,bounds.iloc[:,0],bounds.iloc[:,1],color=color,alpha=.14)
                    if row==1:
                        boundary_field='reward_boundary' if field=='reward_peak_s' else 'omission_boundary'
                        boundary=part[boundary_field].eq(True).to_numpy()
                        ax.scatter(x[boundary],part[field].to_numpy()[boundary],marker='x',s=70,color='black',zorder=4)
                if row==3:
                    ax.plot(x,part.matched_population_auc,'--',color='#666666',label='Population on same trials')
                    ax.axhline(.5,color='gray',lw=.8);ax.set_ylim(0,1.03)
                else:ax.axhline(0,color='gray',lw=.8)
                if row==1:ax.set_ylim(-.52,.52)
                ax.set(xticks=x,xlabel='Chronological block',ylabel=ylabel,title=f'{side} choice')
                ax.legend(frameon=False,fontsize=9,loc='best')
                ax.spines[['top','right']].set_visible(False)
        fig.suptitle(f'December 10 · Unit {unit_id} · {annotation.brain_region} · {annotation.label}',fontsize=20,y=.98)
        fig.subplots_adjust(top=.9,bottom=.1,left=.08,right=.97)
        fig.text(.04,.025,'Green: reward; orange: omission. Responses use matching active embedding trials, averaged over bouts within each trial.\n'
                 '100-ms bins, Gaussian σ=100 ms, ±0.5 s around bout offset. × indicates a boundary maximum, not a resolved interior peak.\n'
                 'Bands: conditional 95% trial-resampling intervals. Negative noise-corrected separation does not imply negative physical distance.\n'
                 'Examples selected from previously discussed neurons; block-specific decoders and population context limit neuron-specific interpretation.',fontsize=9.5)
        fig.savefig(output/f'unit_{unit_id}_offset_and_decoding.png',dpi=160);plt.close(fig)
