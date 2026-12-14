"""Raw session behavior and independently verified saved choice-model performance."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.data.task import audit_trials


def binary_scores(y, p):
    p = np.clip(p, 1e-12, 1-1e-12)
    return float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))), float(np.mean((p >= .5) == y))


def run(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    cfg = OmegaConf.load(source/'config.yaml')
    fits = pd.read_csv(source/'behavior_session_fits.csv', dtype={'animal': str})
    trials = pd.read_csv(source/'behavior_trials.csv', float_precision='round_trip')
    rows, trajectories = [], []
    for fit in fits.sort_values('recording_id').itertuples():
        g = trials.loc[trials.recording_id.eq(fit.recording_id)].copy().reset_index(drop=True)
        if not g.stored_trial_index.is_monotonic_increasing:
            raise ValueError('Saved trial order is not chronological')
        y, reward = g.animal_response.to_numpy(int), g.rewarded.to_numpy(int)
        valid = g.usable.to_numpy(bool)
        cutoff = int(len(g)*(1-cfg.behavior_model.validation_fraction))
        train = valid & (np.arange(len(g)) < cutoff)
        test = valid & (np.arange(len(g)) >= cutoff)
        np.testing.assert_array_equal(test, g.behavior_validation)
        assert (len(g), train.sum(), test.sum()) == (fit.n_trials, fit.n_train, fit.n_test)
        bias = (y[train].sum()+1)/(train.sum()+2)
        previous = np.r_[-1, y[:-1]]
        transition = np.full(len(g), bias)
        conditional = []
        for side in [0, 1]:
            mask = train & (previous == side)
            probability = (y[mask].sum()+1)/(mask.sum()+2)
            transition[previous == side] = probability
            conditional.append(probability)
        g['side_bias_p_right'] = bias
        g['previous_choice_p_right'] = transition
        g['choice_index'] = np.arange(1, len(g)+1)
        g['fit_partition'] = np.where(np.arange(len(g)) < cutoff, 'train', 'test')
        metric = {}
        for model, p in [('q_learning', g.validation_p_right.to_numpy()),
                         ('side_bias', np.full(len(g), bias)), ('previous_choice', transition)]:
            loss, accuracy = binary_scores(y[test], p[test])
            np.testing.assert_allclose([loss, accuracy],
                [getattr(fit, model+'_heldout_log_loss'), getattr(fit, model+'_heldout_accuracy')], atol=1e-10)
            metric[model+'_heldout_log_loss'], metric[model+'_heldout_accuracy'] = loss, accuracy
        full_loss, full_accuracy = binary_scores(y[valid], g.p_right.to_numpy()[valid])
        np.testing.assert_allclose(full_loss*valid.sum(), fit.nll, atol=1e-7)
        with Recording(Path(cfg.data_root)/(fit.recording_id+'.h5')) as recording:
            raw, info = audit_trials(recording)
            raw = raw.loc[raw.stop_time.lt(info['opto_start_s']-3)]
            ordinary = raw.animal_response.isin([0, 1]) & raw.rewarded.isin([0, 1]) & raw.auto_waterL.eq(0) & raw.auto_waterR.eq(0)
            np.testing.assert_array_equal(raw.loc[ordinary, 'stored_trial_index'], g.stored_trial_index)
        pair = valid[1:] & valid[:-1] & (np.diff(g.stored_trial_index) == 1)
        stay = y[1:] == y[:-1]
        win, lose = pair & (reward[:-1] == 1), pair & (reward[:-1] == 0)
        rows.append(dict(recording_id=fit.recording_id, animal=fit.animal, date=fit.recording_id.split('_')[1],
            raw_trials=len(raw), miss_trials=int(raw.animal_response.eq(2).sum()),
            miss_fraction=raw.animal_response.eq(2).mean(), modeled_choice_trials=len(g),
            usable_choice_trials=int(valid.sum()), excluded_choice_trials=int((~valid).sum()),
            train_trials=int(train.sum()), test_trials=int(test.sum()),
            right_fraction=y[valid].mean(), reward_fraction=reward[valid].mean(),
            train_right_fraction=y[train].mean(), test_right_fraction=y[test].mean(),
            stay_fraction=stay[pair].mean(), win_stay_fraction=stay[win].mean(),
            lose_switch_fraction=(~stay)[lose].mean(),
            consecutive_pairs=int(pair.sum()), post_reward_pairs=int(win.sum()), post_omission_pairs=int(lose.sum()),
            previous_choice_p_right_after_left=conditional[0], previous_choice_p_right_after_right=conditional[1],
            full_session_fit_log_loss=full_loss, full_session_fit_accuracy=full_accuracy,
            boundary_parameters=fit.boundary_parameters, **metric))
        trajectories.append(g)
    summary = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output/'session_behavior_and_model_performance.csv', index=False)
    g = pd.concat(trajectories, ignore_index=True)
    g[['recording_id', 'stored_trial_index', 'choice_index', 'animal_response', 'rewarded', 'usable',
       'fit_partition', 'behavior_validation', 'p_right', 'validation_p_right', 'side_bias_p_right',
       'previous_choice_p_right']].to_csv(output/'choice_predictions.csv', index=False)
    plot_summary(summary, output)
    plot_traces(summary, trajectories, output)
    display = ['animal','date','usable_choice_trials','miss_fraction','right_fraction','reward_fraction',
               'stay_fraction','win_stay_fraction','lose_switch_fraction','full_session_fit_accuracy',
               'q_learning_heldout_accuracy','q_learning_heldout_log_loss','previous_choice_heldout_log_loss',
               'side_bias_heldout_log_loss']
    print(summary[display].round(4).to_string(index=False), flush=True)
    for model in ['q_learning','previous_choice','side_bias']:
        print(model, 'pooled test log loss', np.average(summary[model+'_heldout_log_loss'],weights=summary.test_trials),
              'pooled test accuracy', np.average(summary[model+'_heldout_accuracy'],weights=summary.test_trials), flush=True)
    print(f'Validated saved scores for all {len(summary)} sessions. Saved {output}', flush=True)


def plot_summary(frame, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = frame.animal+' · '+frame.date
    positions = np.arange(len(frame))
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True, layout='constrained')
    for model, name, color in [('side_bias','Fixed choice bias','#999999'),
                                ('previous_choice','Previous choice','#D17B36'),
                                ('q_learning','Q-learning','#2D7FA3')]:
        axes[0].plot(frame[model+'_heldout_log_loss'],positions,'o-',color=color,label=name,lw=.8,ms=6)
        axes[1].plot(frame[model+'_heldout_accuracy'],positions,'o-',color=color,label=name,lw=.8,ms=6)
    axes[0].axvline(np.log(2),color='#BBBBBB',ls='--',lw=1,label='50/50 choice probability')
    axes[0].set(xlabel='Held-out log loss (lower is better)',yticks=positions,yticklabels=labels)
    axes[0].invert_yaxis()
    axes[1].set(xlabel='Held-out choice accuracy',xlim=(0,1.03))
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, fontsize=9, loc='outside lower center', ncol=4)
    fig.suptitle('Choice prediction on the last 20% of each session',fontsize=17)
    fig.savefig(output/'held_out_model_comparison.png',dpi=180,facecolor='white')
    plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(17,7),sharey=True,layout='constrained')
    for column,name,color in [('reward_fraction','Rewarded choices','#33886A'),
                               ('miss_fraction','Missed trials','#B25876')]:
        axes[0].plot(frame[column],positions,'o-',color=color,label=name,lw=.8)
    for column,name,color in [('train_right_fraction','First 80%','#888888'),
                               ('test_right_fraction','Last 20%','#2D7FA3')]:
        axes[1].plot(frame[column],positions,'o-',color=color,label=name,lw=.8)
    for column,name,color in [('stay_fraction','Repeat previous choice','#777777'),
                               ('win_stay_fraction','Stay after reward','#33886A'),
                               ('lose_switch_fraction','Switch after omission','#AD6739')]:
        axes[2].plot(frame[column],positions,'o-',color=color,label=name,lw=.8)
    axes[0].set(yticks=positions,yticklabels=labels,xlabel='Fraction of choices / trials')
    axes[0].invert_yaxis()
    axes[1].set_xlabel('Fraction choosing right')
    axes[2].set_xlabel('Fraction of consecutive choice pairs')
    for ax in axes:
        ax.set_xlim(0,1.03)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
        ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.12))
    fig.suptitle('Observed behavior across the 11 sessions',fontsize=18)
    fig.savefig(output/'observed_session_behavior.png',dpi=180,facecolor='white')
    plt.close(fig)


def plot_traces(summary, trajectories, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    for animal, sessions in summary.groupby('animal',sort=False):
        fig,axes=plt.subplots(len(sessions),1,figsize=(14,3.1*len(sessions)),squeeze=False)
        for ax, row in zip(axes[:,0],sessions.itertuples()):
            g=next(x for x in trajectories if x.recording_id.iloc[0]==row.recording_id)
            x=g.choice_index.to_numpy()
            observed=g.animal_response.where(g.usable).rolling(20,min_periods=5).mean()
            fitted=g.p_right.where(g.usable).rolling(20,min_periods=5).mean()
            validated=g.validation_p_right.where(g.usable).rolling(20,min_periods=5).mean()
            cutoff=int((g.fit_partition=='train').sum())
            ax.axvspan(cutoff+.5,len(g)+.5,color='#F0E6D8',alpha=.6)
            ax.scatter(x,g.animal_response,c=np.where(g.rewarded,'#33886A','#AC688A'),s=8,alpha=.35,linewidths=0)
            ax.plot(x,observed,color='#222222',lw=1.8)
            ax.plot(x,fitted,color='#2D7FA3',lw=1.8)
            ax.plot(x[cutoff:],validated.iloc[cutoff:],color='#D17B36',lw=1.8,ls='--')
            ax.axvline(cutoff+.5,color='#888888',ls=':',lw=.8)
            ax.set(title=f'{row.date} · {row.usable_choice_trials} scored choices · {row.test_trials} held out',
                   ylim=(-.06,1.06),xlim=(0,len(g)+1),ylabel='Right-choice fraction / probability',xlabel='Ordinary choice-trial index')
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.spines[['top','right']].set_visible(False)
        handles=[Line2D([],[],color=c,ls=style,label=label) for c,style,label in [
            ('#222222','-','Observed choices (20-trial average)'),
            ('#2D7FA3','-','Full-session fit (20-trial average)'),
            ('#D17B36','--','Held-out prediction (20-trial average)')]]
        handles.extend([Line2D([],[],color=c,marker='o',ls='',label=l,ms=4)
                        for c,l in [('#33886A','Rewarded trial'),('#AC688A','Omission trial')]])
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.945),ncol=3,frameon=False,fontsize=9)
        fig.suptitle(f'Animal {animal}: observed choices and Q-learning predictions',fontsize=17,y=.99)
        fig.subplots_adjust(left=.08,right=.98,bottom=.06,top=.84,hspace=.45)
        fig.savefig(output/f'choice_history_animal_{animal}.png',dpi=180,facecolor='white')
        plt.close(fig)
