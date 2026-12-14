"""Display held-out count accuracy and within-neuron modulation readouts."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


TARGETS = ['spikes_after_offset', 'spikes_during_bout', 'licks_during_bout']
TITLES = ['Spikes after offset', 'Spikes during bout', 'Licks during bout']


def plot_results(metrics, predictions, neurons, output, cfg):
    fig, axes = plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    selected = predictions[predictions.evaluation.eq('trial_cv')]
    for ax,target,title in zip(axes,TARGETS,TITLES):
        observed = selected[target].to_numpy()
        predicted = selected['joint_'+target].to_numpy()
        score = metrics[metrics.evaluation.eq('trial_cv') & metrics.model.eq('joint') & metrics.target.eq(target)].iloc[0]
        # Signed log coordinates retain negative predictions without clipping them.
        transform = lambda x: np.sign(x)*np.log1p(abs(x))
        high = max(observed.max(),predicted.max())
        low = min(0,predicted.min())
        artist = ax.hexbin(transform(observed),transform(predicted),gridsize=45,mincnt=1,bins='log',cmap='viridis',linewidths=0)
        bounds = transform(np.array([low,high]))
        ax.plot(bounds,bounds,'--',color='#777',lw=1)
        ticks = np.array([v for v in [-100,-30,-10,-3,-1,0,1,3,10,30,100,300] if low<=v<=high])
        ax.set(xticks=transform(ticks),xticklabels=ticks,yticks=transform(ticks),yticklabels=ticks,
               xlabel='Observed count',ylabel='Predicted count',title=f'{title}\nR² = {score.r2:.2f} · r = {score.pearson_r:.2f}')
        ax.spines[['top','right']].set_visible(False)
        fig.colorbar(artist,ax=ax,label='Neuron–trial pairs',shrink=.7)
    fig.suptitle('December 10 · Counts decoded from joint representation\n5-fold held-out-trial predictions · Axes use signed log(1 + count) spacing',fontsize=15)
    fig.savefig(output/'held_out_count_predictions.png',dpi=int(cfg.dpi));plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(14,5.2),layout='constrained',sharey=True)
    models = ['condition_mean','condition_duration','joint']
    labels = ['Neuron +\ntrial type','Neuron + trial type\n+ duration','Joint\nrepresentation']
    for ax,target,title in zip(axes,TARGETS,TITLES):
        for shift,evaluation,label,color in [(-.18,'trial_cv','Shuffled trial folds','#317e9b'),(.18,'time_block_cv','Contiguous time folds','#d08037')]:
            rows = metrics[metrics.evaluation.eq(evaluation) & metrics.target.eq(target)].set_index('model').loc[models]
            positions = np.arange(3)+shift
            # Bootstrap intervals need not be centered on the point estimate.
            ax.bar(positions,rows.r2,width=.34,color=color,label=label)
            ax.vlines(positions,rows.r2_lower,rows.r2_upper,color='#333',lw=1)
        ax.axhline(0,c='#777',lw=.8)
        local_labels = labels if target != 'licks_during_bout' else ['Trial type','Trial type\n+ duration','Joint\nrepresentation']
        ax.set(xticks=np.arange(3),xticklabels=local_labels,title=title,ylabel='Held-out R²')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=9,loc='upper left')
    fig.suptitle('How much count variance does the joint representation explain?\nNested 5-fold readout CV · 95% intervals resample recording-time blocks',fontsize=15)
    fig.savefig(output/'count_decoding_comparison.png',dpi=int(cfg.dpi));plt.close(fig)

    fig,axes = plt.subplots(1,2,figsize=(10,4.8),layout='constrained')
    for ax,target,title in zip(axes,TARGETS[:2],TITLES[:2]):
        part = neurons[neurons.evaluation.eq('trial_cv') & neurons.target.eq(target) & neurons.eligible]
        for column,label,color in [('r','Across-trial r','#317e9b'),('condition_residual_r','Within-trial-type residual r','#d08037')]:
            values = part[column].dropna().to_numpy()
            ax.hist(values,bins=np.linspace(-1,1,31),histtype='step',lw=2,color=color,
                label=f'{label}\nMedian {np.median(values):.2f}')
        ax.axvline(0,c='#999',lw=.8)
        ax.set(title=f'{title} · {len(part)} neurons',xlabel='Observed–predicted correlation',ylabel='Neurons')
        ax.legend(frameon=False,fontsize=10)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Does decoding track changes within the same neuron?\nHeld-out trials · Neurons with spikes on at least 20 trials',fontsize=15)
    fig.savefig(output/'within_neuron_count_decoding.png',dpi=int(cfg.dpi));plt.close(fig)
