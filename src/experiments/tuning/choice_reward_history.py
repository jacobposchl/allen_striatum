"""Test choice-specific versus cross-choice reward-history associations with offset timing."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import norm, false_discovery_control

from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.bout_event_peak_timing import peak_timing


def past_side_histories(trials, length):
    """History precedes the current trial; ambiguous chosen-side outcomes invalidate that window."""
    queues = [[], []]
    last = [None, None]
    rows = []
    for position, trial in enumerate(trials.itertuples()):
        history = []
        ages = []
        for side in range(2):
            recent = queues[side][-length:]
            history.append(float(np.mean(recent)) if len(recent) == length and np.isfinite(recent).all() else np.nan)
            ages.append(position - last[side] if last[side] is not None else np.nan)
        rows.append((*history, *ages))
        if trial.animal_response in [0, 1]:
            side = int(trial.animal_response)
            known = trial.usable and trial.rewarded in [0, 1]
            queues[side].append(float(trial.rewarded) if known else np.nan)
            last[side] = position
    return pd.DataFrame(rows, index=trials.index,
                        columns=['history_left', 'history_right', 'age_left', 'age_right'])


def ridge_predictions(x, y, train, test, alphas):
    valid = train & np.isfinite(y)
    a, b = x[valid], y[valid]
    if len(b) <= x.shape[1] + 3:
        raise ValueError('Insufficient training observations for history model')
    center, scale = a.mean(0), a.std(0)
    scale[scale < 1e-10] = 1
    a = (a - center) / scale
    b_mean = b.mean(); b = b - b_mean
    gram = a.T @ a / len(b)
    cross = a.T @ b / len(b)
    values, vectors = np.linalg.eigh(gram)
    coefficients = vectors @ ((vectors.T @ cross)[:, None] /
                             (np.maximum(values, 0)[:, None] + np.asarray(alphas)[None]))
    return b_mean + ((x[test] - center) / scale) @ coefficients


def purged_mask(indices, available, held_ids, purge):
    mask = available.copy()
    for index in held_ids:
        mask &= abs(indices - index) > purge
    return mask


def history_effects(x, y, original_indices, history_start, bandwidth, global_trial_count):
    """OLS effect contrasts with Bartlett HAC covariance on original trial positions."""
    valid = np.isfinite(y)
    design = np.c_[np.ones(valid.sum()), x[valid]]
    target = y[valid]
    rank = np.linalg.matrix_rank(design)
    if rank != design.shape[1]:
        raise ValueError('History effect design is rank deficient')
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    residual = target - design @ coefficients
    bread = np.linalg.pinv(design.T @ design)
    scores = np.zeros((global_trial_count, design.shape[1]))
    scores[original_indices[valid]] = design * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, bandwidth + 1):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (bandwidth + 1)) * (cross + cross.T)
    covariance = bread @ meat @ bread * len(target) / (len(target) - design.shape[1])
    contrasts = np.zeros((6, design.shape[1]))
    contrasts[:4, history_start + 1:history_start + 5] = np.eye(4)
    contrasts[4] = contrasts[0] - contrasts[2]
    contrasts[5] = contrasts[3] - contrasts[1]
    effect = contrasts @ coefficients
    se = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', contrasts, covariance, contrasts), 0))
    p = 2 * norm.sf(np.divide(abs(effect), se, out=np.full(6, np.inf), where=se > 0))
    return effect, se, p


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    original = OmegaConf.load(source / 'config.yaml')
    trials = pd.read_csv(source / 'trials.csv')
    units = pd.read_csv(Path(original.source) / 'units.csv')
    with Recording(original.recording) as recording:
        audited, _ = audit_trials(recording)
    histories = past_side_histories(audited, int(cfg.history_trials))
    selected = audited.loc[trials.trial_index]
    condition = np.char.add(np.where(selected.animal_response.eq(0), 'left', 'right'),
                            np.where(selected.rewarded, '_reward', '_omission'))
    np.testing.assert_array_equal(condition, trials.condition)
    frame = trials.copy()
    for name in histories:
        frame[name] = histories.loc[trials.trial_index, name].to_numpy()
    for name in ['stored_trial_index', 'animal_response', 'rewarded', 'reward_probabilityL', 'reward_probabilityR']:
        frame[name] = selected[name].to_numpy()
    bouts = pd.read_csv(source / 'included_bouts.csv')
    frame['bout_duration_s'] = frame.trial_index.map(bouts.groupby('trial_index').duration_s.mean())
    with np.load(source / 'cache/peak_timing.npz') as cache:
        np.testing.assert_array_equal(cache['unit_ids'], units.id)
        event = int(np.flatnonzero(cache['event_types'] == 'offset')[0])
        target, boundary = peak_timing(cache['trial_rate_hz'][:, :, event], cache['offsets_s'])
    full_frame = frame.copy()
    eligible = np.isfinite(frame[['history_left', 'history_right', 'age_left', 'age_right', 'bout_duration_s']]).all(axis=1)
    frame = frame.loc[eligible].reset_index(drop=True)
    target, boundary = target[eligible], boundary[eligible]
    support = np.stack([np.sum(np.isfinite(target[frame.condition.eq(c)]), axis=0)
                        for c in ['left_reward', 'right_reward', 'left_omission', 'right_omission']])
    retain = (np.isfinite(target).sum(0) >= int(cfg.minimum_trials)) & (support >= int(cfg.minimum_condition_trials)).all(0)
    metadata = units.loc[retain].reset_index(drop=True)
    target, boundary = target[:, retain], boundary[:, retain]
    if not len(metadata) or not np.isfinite(frame.select_dtypes('number')).all().all():
        raise ValueError('History/support filtering leaves no valid cohort or invalid predictors')
    side = frame.animal_response.to_numpy(dtype=int)
    choice = 2 * side - 1
    reward = 2 * frame.rewarded.to_numpy() - 1
    clock = (frame.trial_index.to_numpy() / max(audited.index)) * 2 - 1
    baseline_names = ['current_choice', 'current_outcome', 'current_choice_outcome', 'log_bout_duration',
                      'recording_time', 'recording_time_squared', 'probability_left', 'probability_right',
                      'log_trials_since_left', 'log_trials_since_right']
    base = np.column_stack([choice, reward, choice * reward, np.log1p(frame.bout_duration_s), clock, clock**2,
                            frame.reward_probabilityL, frame.reward_probabilityR,
                            np.log1p(frame.age_left), np.log1p(frame.age_right)])
    if not bool(cfg.get('include_schedule_and_age', True)):
        base = base[:, :6]
        baseline_names = baseline_names[:6]
    h = frame[['history_left', 'history_right']].to_numpy() - .5
    full_h = np.column_stack([h[:, 0] * (side == 0), h[:, 1] * (side == 0),
                              h[:, 0] * (side == 1), h[:, 1] * (side == 1)])
    designs = {'baseline': base, 'matching_history': np.c_[base, full_h[:, [0, 3]]],
               'opposite_history': np.c_[base, full_h[:, [1, 2]]],
               'shared_history': np.c_[base, h], 'full_history': np.c_[base, full_h]}
    model_names = list(designs)
    alphas = np.array(cfg.ridge_alphas, dtype=float)
    indices = frame.trial_index.to_numpy(dtype=int)
    folds = np.array_split(np.arange(len(frame)), int(cfg.outer_folds))
    predictions = np.full((len(model_names), len(frame), len(metadata)), np.nan)
    fold_ids = np.full(len(frame), -1, int)
    fits = []
    print(f'{len(frame)} trials with unambiguous prior histories; {len(metadata)} supported neurons', flush=True)
    for fold, test_rows in enumerate(folds):
        test = np.zeros(len(frame), bool); test[test_rows] = True; fold_ids[test] = fold + 1
        train = purged_mask(indices, ~test, indices[test], int(cfg.purge_trials))
        inner_blocks = np.array_split(np.flatnonzero(train), int(cfg.inner_folds))
        for m, name in enumerate(model_names):
            x = designs[name]
            errors = np.zeros((len(metadata), len(alphas)))
            for inner_rows in inner_blocks:
                validation = np.zeros(len(frame), bool); validation[inner_rows] = True
                inner_train = purged_mask(indices, train & ~validation, indices[validation], int(cfg.purge_trials))
                for u in range(len(metadata)):
                    pred = ridge_predictions(x, target[:, u], inner_train, validation, alphas)
                    errors[u] += np.nansum((target[validation, u, None] - pred)**2, axis=0)
            best = np.argmin(errors, axis=1)
            for u in range(len(metadata)):
                alpha = alphas[best[u]]
                predictions[m, test, u] = ridge_predictions(x, target[:, u], train, test, [alpha])[:, 0]
                fits.append(dict(fold=fold+1, model=name, unit_id=int(metadata.id.iloc[u]), alpha=alpha))
        print(f'Cross-validation fold {fold+1}/{len(folds)} complete', flush=True)
    if not np.isfinite(predictions).all() or (fold_ids < 0).any():
        raise ValueError('Incomplete held-out predictions')
    target_mean = np.nanmean(target, axis=0)
    sst_by_unit = np.nansum((target - target_mean)**2, axis=0)
    errors = (predictions - target[None])**2
    sse = np.nansum(errors, axis=1)
    baseline_sse = sse[0]
    unit_rows, summary = [], []
    # Resample original chronological trial blocks jointly for all neurons.
    block_ids = indices // int(cfg.bootstrap_block_trials)
    blocks = np.unique(block_ids)
    block_sse = np.stack([np.nansum(errors[:, block_ids == b], axis=(1, 2)) for b in blocks])
    block_sst = np.array([np.nansum((target[block_ids == b]-target_mean)**2) for b in blocks])
    rng = np.random.default_rng(int(cfg.seed))
    draws = rng.integers(0, len(blocks), (int(cfg.bootstrap_repeats), len(blocks)))
    boot_sse = block_sse[draws].sum(1)
    boot_sst = block_sst[draws].sum(1)
    for m, name in enumerate(model_names):
        r2 = 1 - sse[m].sum() / sst_by_unit.sum()
        gain = (baseline_sse.sum() - sse[m].sum()) / sst_by_unit.sum()
        interval = np.quantile((boot_sse[:, 0]-boot_sse[:, m])/boot_sst, [.025,.975])
        per_gain = (baseline_sse-sse[m])/sst_by_unit
        summary.append(dict(model=name, r2=r2, gain_r2=gain, gain_ci_low=interval[0], gain_ci_high=interval[1],
                            median_neuron_gain=float(np.median(per_gain)), units_improved=int((per_gain>0).sum()),
                            units=len(metadata), trials=len(frame)))
        for u, row in metadata.iterrows():
            unit_rows.append(dict(unit_id=int(row.id), model=name, r2=1-sse[m,u]/sst_by_unit[u],
                                  gain_r2=per_gain[u], observations=int(np.isfinite(target[:,u]).sum())))
    contrast_names = ['left_history_on_left', 'right_history_on_left', 'left_history_on_right',
                       'right_history_on_right', 'left_specificity', 'right_specificity']
    effects = []
    for u, row in metadata.iterrows():
        values, se, p = history_effects(designs['full_history'], target[:,u], indices,
            len(baseline_names), int(cfg.hac_lag_trials), len(audited))
        for name, value, error, probability in zip(contrast_names, values, se, p):
            effects.append(dict(unit_id=int(row.id), region=row.ccf_acronym, label=row.label,
                                decoder_label=row.decoder_label, contrast=name, effect_ms=value*1000,
                                se_ms=error*1000, p=probability))
    effects = pd.DataFrame(effects)
    effects['q_bh'] = false_discovery_control(effects.p.to_numpy(), method='bh')
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary); unit_rows=pd.DataFrame(unit_rows)
    summary.to_csv(output/'model_comparison.csv',index=False)
    unit_rows.to_csv(output/'neuron_prediction_scores.csv',index=False)
    effects.to_csv(output/'neuron_history_effects.csv',index=False)
    pd.DataFrame(fits).to_csv(output/'ridge_selections.csv',index=False)
    full_frame['eligible_history'] = eligible.to_numpy()
    full_frame.to_csv(output/'trial_histories.csv',index=False)
    frame['test_fold']=fold_ids;frame.to_csv(output/'analysis_trials.csv',index=False)
    support_table=units[['id','ccf_acronym','label','decoder_label']].copy()
    support_table['retained']=retain
    for name, count in zip(['left_reward','right_reward','left_omission','right_omission'],support):
        support_table[name+'_valid_peaks']=count
    support_table.to_csv(output/'neuron_support.csv',index=False)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/predictions.npz',target_s=target,boundary_peak=boundary,
        predictions_s=predictions,model_names=model_names,unit_ids=metadata.id.to_numpy(),trial_index=indices,fold_ids=fold_ids)
    OmegaConf.save(cfg,output/'config.yaml')
    plot(output,summary,effects)
    print(summary.to_string(index=False),flush=True)
    print('\nBH discoveries by contrast:\n'+effects.assign(significant=effects.q_bh.lt(.05)).groupby('contrast').significant.sum().to_string(),flush=True)
    (output/'methods.txt').write_text(
        f'Question: does prior poor reward history shift offset timing selectively for that choice or across choices?\\n'
        f'Source: {source}. Retain {len(frame)} bout-containing trials and {len(metadata)} neurons.\\n'
        f'History uses the previous {cfg.history_trials} actual choices of each side, excluding current trial. '
        'Construct on the complete canonical trial table before selecting bout trials; no-response trials '
        'do not update either history. A chosen trial flagged unusable by the canonical reward audit inserts '
        'an unknown outcome into that side history, making it unavailable until that entry leaves the '
        'history window. Require both histories complete and unambiguous. History is reward fraction, '
        'not the scheduled reward probability. Also track time since each side was last chosen.\\n'
        'Target is peak firing latency from the current trial alone: previously cached 100-ms firing bins '
        'and 100-ms Gaussian temporal smoothing, averaged over multiple bouts within the same trial. '
        'Search -0.5 to +0.5 s around offset, retaining boundary maxima. No cross-trial response averaging, '
        'future-trial input, or direct history overlap in the response estimate. Flat or disjoint tied '
        'maxima are missing. This is peak time, not activation onset or an exclusive firing interval.\\n'
        f'Neuron support: >= {cfg.minimum_trials} finite trial targets and >= {cfg.minimum_condition_trials} '
        f'in each current choice/outcome category. One model per neuron. Baseline predictors: {baseline_names}.\\n'
        'Matching-history model adds left history on left choices and right history on right choices '
        '(two slopes). Opposite-history model adds the other two slopes. Shared-history model adds '
        'left and right histories each with one slope shared across current choices (two slopes). '
        'Full-history model adds four slopes: each history on each current choice. All models retain '
        'the baseline controls, allowing current reward/omission means to differ by choice.\\n'
        f'{cfg.outer_folds} chronological outer trial blocks, with +/-{cfg.purge_trials} original trials '
        f'purged; {cfg.inner_folds} similarly purged inner blocks choose ridge alpha per neuron/model. '
        'Predictor scaling/centering and intercept fit only on training observations. Ridge objective '
        'is mean squared error + alpha*coefficient norm squared. CV uses observed past task outcomes '
        'on test trials, as those histories are available at trial start; this is not open-loop forecasting.\\n'
        'Report pooled held-out R2 with denominator summed within-neuron target variation, plus per-neuron '
        'R2. Gains are relative to the matched baseline model. Descriptive 95% intervals resample '
        f'{cfg.bootstrap_block_trials}-original-trial blocks jointly across neurons for fixed out-of-fold '
        'prediction errors; they do not refit models or capture all model-training uncertainty.\\n'
        'For interpretable effect directions, fit unpenalized full models on all eligible observations. '
        'Effects are milliseconds per reward-history change from 0 to 1. Positive slope means poorer '
        'history is associated with earlier peaks. Bartlett HAC standard errors use original trial '
        f'positions and {cfg.hac_lag_trials} lags (missing targets contribute zero scores), with '
        'normal-reference two-sided tests and BH across six contrasts times all retained neurons. '
        'Specificity contrasts compare the same history effect on matching versus opposite choices. '
        'A nonsignificant opposite-choice effect alone does not establish specificity. These are '
        'exploratory tests after this recording and hypothesis were inspected.\\n'
        'This observational analysis cannot establish learning, causality, or a new-session result. '
        'Choice sampling, stale unchosen-side history, correlated values, movement and sparse peaks '
        'limit interpretation. Bout-duration adjustment conditions on a potential mediator.\\n'.replace('\\n','\n'))


def plot(output,summary,effects):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    selected=summary[summary.model.ne('baseline')]
    names={'matching_history':'Matching-choice\nhistory','opposite_history':'Opposite-choice\nhistory',
           'shared_history':'History shared\nacross choices','full_history':'Separate effects\nfor each choice'}
    fig,ax=plt.subplots(figsize=(11,6))
    values=selected.gain_r2.to_numpy()
    # Fixed-error bootstrap intervals need not be centered exactly on the estimate.
    ax.bar(np.arange(len(selected)),values,color=['#0072b2','#aaa','#d55e00','#7b3294'],alpha=.85)
    for j,row in enumerate(selected.itertuples()):
        ax.plot([j,j],[row.gain_ci_low,row.gain_ci_high],color='black',lw=1.4)
        ax.plot([j-.07,j+.07],[row.gain_ci_low]*2,color='black',lw=1.4)
        ax.plot([j-.07,j+.07],[row.gain_ci_high]*2,color='black',lw=1.4)
    ax.axhline(0,color='#555',lw=.8)
    ax.set(xticks=np.arange(len(selected)),xticklabels=[names[n] for n in selected.model],
           ylabel='Additional held-out peak-timing variance explained (ΔR²)')
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Does past reward history add information about offset timing?',fontsize=15)
    baseline=summary[summary.model.eq('baseline')].iloc[0]
    ax.set_title(f'{baseline.units} neurons · {baseline.trials} trials · Current choice/outcome and behavioral controls included',fontsize=10,pad=16)
    fig.text(.5,.025,'Past five choices per side; current trial excluded · Single-trial peak targets · Trial-block cross-validation\n'
             'Error bars: 95% trial-block resampling intervals for fixed held-out predictions',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.93]);fig.savefig(output/'reward_history_prediction.png',dpi=190,facecolor='white');plt.close(fig)
    wide=effects.pivot(index='unit_id',columns='contrast',values='effect_ms')
    q=effects.pivot(index='unit_id',columns='contrast',values='q_bh')
    fig,axes=plt.subplots(1,2,figsize=(13,6),sharex=True,sharey=True)
    bound=np.ceil(np.nanmax(abs(wide[['left_history_on_left','left_history_on_right',
                                         'right_history_on_left','right_history_on_right']].to_numpy()))/100)*100
    for ax,side,same,other in [(axes[0],'Left','left_history_on_left','left_history_on_right'),
                              (axes[1],'Right','right_history_on_right','right_history_on_left')]:
        significant=q[same].lt(.05)|q[other].lt(.05)|q[side.lower()+'_specificity'].lt(.05)
        ax.scatter(wide.loc[~significant,same],wide.loc[~significant,other],s=18,c='#aaa',alpha=.6)
        ax.scatter(wide.loc[significant,same],wide.loc[significant,other],s=32,c='#0072b2',alpha=.85,label='At least one BH q < 0.05')
        ax.axhline(0,color='#777',lw=.8);ax.axvline(0,color='#777',lw=.8)
        ax.plot([-bound,bound],[-bound,bound],ls='--',color='#bbb',lw=1)
        ax.set(title=f'{side}-side reward history',xlabel='Effect on matching-choice trials (ms)',
               ylabel='Effect on opposite-choice trials (ms)',xlim=(-bound,bound),ylim=(-bound,bound))
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Does the same history shift timing on one choice or both?',fontsize=16)
    fig.text(.5,.025,'Each dot = neuron · Positive: poorer history → earlier peak · Effects per history reward fraction 0 → 1\n'
             'Diagonal: equal effects across choices; horizontal direction: predominantly matching-choice association',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.09,1,.92]);fig.savefig(output/'history_effects_across_choices.png',dpi=190,facecolor='white');plt.close(fig)
