"""Same-side omission history and R6 population prevalence, with block uncertainty."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.preprocessing import SplineTransformer

from src.data.recording import Recording
from src.data.task import read_trials


def same_choice_history(trials):
    """Count omissions since the last reward on that side; ignore other-side choices."""
    streaks = [np.nan, np.nan]
    records = []
    for row in trials.sort_values('stored_trial_index').itertuples():
        if row.animal_response not in (0, 1):
            continue
        side = int(row.animal_response)
        valid = row.rewarded in (0, 1) and row.auto_waterL == 0 and row.auto_waterR == 0
        records.append(dict(stored_trial_index=row.stored_trial_index, right=side,
                            reward=row.rewarded if valid else np.nan,
                            prior_same_choice_omissions=streaks[side]))
        # Unknown histories remain censored until an observed reward resets them.
        if not valid:
            streaks[side] = np.nan
        elif row.rewarded == 1:
            streaks[side] = 0
        else:
            streaks[side] += 1
    return pd.DataFrame(records)


def mean_with_weights(values, mask, weights):
    denominator = weights[mask].sum()
    return np.dot(values[mask], weights[mask]) / denominator if denominator else np.nan


def design_effect(matrix, y, mask, weights):
    w = np.sqrt(weights[mask])
    weighted = matrix[mask] * w[:, None]
    if np.linalg.matrix_rank(weighted) < matrix.shape[1]:
        return np.nan
    coefficients = np.linalg.lstsq(weighted, y[mask] * w, rcond=None)[0]
    return coefficients[1]


def analyze(frame, cfg):
    y = frame.R6.to_numpy()
    known = frame.prior_same_choice_omissions.notna().to_numpy()
    rewarded = known & frame.reward.eq(1).to_numpy()
    omitted = known & frame.reward.eq(0).to_numpy()
    multiple = frame.prior_same_choice_omissions.ge(cfg.minimum_omissions).to_numpy()
    bins = frame.prior_same_choice_omissions.clip(upper=3).to_numpy()
    strata = {'All choices': np.ones(len(frame), bool), 'Left choice': frame.right.eq(0).to_numpy(),
              'Right choice': frame.right.eq(1).to_numpy()}
    probability = pd.get_dummies(frame.chosen_probability, drop_first=True, dtype=float).to_numpy()
    time = SplineTransformer(n_knots=cfg.time_spline_knots, degree=3, include_bias=False).fit_transform(
        frame[['recording_minute']])
    duration = SplineTransformer(n_knots=cfg.duration_spline_knots, degree=3, include_bias=False).fit_transform(
        frame[['bout_duration_s']])
    context = np.column_stack([np.ones(len(frame)), multiple, frame.right, probability, time])
    timing = np.column_stack([context, duration, frame.reaction_time])
    for matrix in [context, timing]:
        if np.linalg.matrix_rank(matrix[rewarded]) != matrix.shape[1]:
            raise ValueError('Rewarded-trial adjustment is not identifiable.')
    groups = [(side, outcome, k, selection & (rewarded if outcome == 'Reward' else omitted) & (bins == k))
              for side, selection in strata.items() for outcome in ['Reward', 'Omission'] for k in range(4)]
    ids = frame.stored_trial_index.to_numpy()
    block_id = ids // cfg.bootstrap_block_trials
    unique_blocks = np.unique(block_id)
    block_lookup = np.searchsorted(unique_blocks, block_id)
    rng = np.random.default_rng(cfg.seed)
    all_means, contrasts = [], []
    for repeat in range(cfg.bootstrap_repeats + 1):
        if repeat == 0:
            weights = np.ones(len(frame))
        else:
            counts = np.bincount(rng.integers(0, len(unique_blocks), len(unique_blocks)), minlength=len(unique_blocks))
            weights = counts[block_lookup]
        all_means.append([mean_with_weights(y, mask, weights) for _, _, _, mask in groups])
        effects = []
        for selected in strata.values():
            effects.append(mean_with_weights(y, rewarded & selected & multiple, weights) -
                           mean_with_weights(y, rewarded & selected & ~multiple, weights))
        effects.extend([design_effect(context, y, rewarded, weights),
                        design_effect(timing, y, rewarded, weights)])
        effects.append(mean_with_weights(y, rewarded, weights) - mean_with_weights(y, omitted, weights))
        contrasts.append(effects)
    all_means, contrasts = np.asarray(all_means), np.asarray(contrasts)
    summaries = []
    for column, (side, outcome, k, mask) in enumerate(groups):
        samples = all_means[1:, column]
        summaries.append(dict(choice=side, outcome=outcome, omissions='3+' if k == 3 else str(k),
            trials=int(mask.sum()), mean=all_means[0, column],
            low=np.nanquantile(samples, .025), high=np.nanquantile(samples, .975)))
    names = ['Rewarded: all choices', 'Rewarded: left choice', 'Rewarded: right choice',
             'Rewarded: adjusted for choice, time, reward probability',
             'Rewarded: additionally adjusted for bout duration and latency',
             'All rewards minus all omissions']
    effects = []
    for column, name in enumerate(names):
        samples = contrasts[1:, column]
        effects.append(dict(comparison=name, difference=contrasts[0, column],
                            low=np.nanquantile(samples, .025), high=np.nanquantile(samples, .975),
                            valid_bootstrap_draws=int(np.isfinite(samples).sum())))
    if min(row['valid_bootstrap_draws'] for row in effects) < .95 * cfg.bootstrap_repeats:
        raise ValueError('Too many bootstrap resamples lack identifiable comparisons.')
    return pd.DataFrame(summaries), pd.DataFrame(effects)


def plot(cfg, output, summaries, effects):
    fig = plt.figure(figsize=(15, 10))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=.65, wspace=.25)
    fig.subplots_adjust(left=.08, right=.97, bottom=.09, top=.83)
    for column, choice in enumerate(['All choices', 'Left choice', 'Right choice']):
        ax = fig.add_subplot(grid[0, column])
        for outcome, color, shift in [('Reward', '#aa3377', -.045), ('Omission', '#888888', .045)]:
            subset = summaries[(summaries.choice == choice) & (summaries.outcome == outcome)]
            x = np.arange(4) + shift
            ax.plot(x, subset['mean'] * 100, 'o-', color=color, label=outcome, lw=2)
            ax.vlines(x, subset.low * 100, subset.high * 100, color=color, lw=1.5)
            for index, row in enumerate(subset.itertuples()):
                ax.text(index + shift, row.high * 100 + (.8 if outcome == 'Reward' else .3),
                        f'n={row.trials}', color=color, ha='center', fontsize=9)
        ax.set(title=choice, xticks=range(4), xticklabels=['0', '1', '2', '3+'],
               xlabel='Prior consecutive omissions for that choice', ylim=(0, max(summaries.high) * 100 + 3))
        if column == 0:
            ax.set_ylabel('Mean neurons assigned to R6 (%)')
            ax.legend(frameon=False, fontsize=10)
    ax = fig.add_subplot(grid[1, :])
    selected = effects.iloc[:5]
    labels = ['All rewarded trials', 'Left-reward trials', 'Right-reward trials',
              'Adjusted: choice, time, reward probability', 'Also adjusted: bout duration and latency']
    for i, row in enumerate(selected.itertuples()):
        color = '#aa3377' if i < 3 else '#344e66'
        ax.plot([row.low * 100, row.high * 100], [i, i], color=color, lw=2)
        ax.scatter(row.difference * 100, i, c=color, s=40, zorder=3)
    ax.axvline(0, color='#888888', linestyle='--', lw=1)
    ax.set(yticks=range(5), yticklabels=labels, ylim=(4.6, -.6),
           xlabel='R6 prevalence after ≥2 omissions minus after 0–1 omissions (percentage points)',
           title='On rewarded trials: is R6 more prevalent after multiple same-choice omissions?')
    # Leave space for the long contrast labels without shrinking the top panels.
    box = ax.get_position()
    ax.set_position([.34, box.y0, .63, box.height])
    fig.suptitle('December 10 · Does reward after repeated omissions recruit R6?', fontsize=20, y=.97)
    fig.text(.5, .925, 'History follows each choice separately; opposite-choice trials do not reset the streak', ha='center', fontsize=12)
    fig.text(.5, .89, '95% intervals resample 20-trial recording blocks · Histories use the complete behavioral trial table', ha='center', fontsize=11)
    fig.savefig(output / 'r6_same_choice_omission_history.png', dpi=cfg.dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    source_path = pd.read_csv(source / 'recordings.csv').source_path.iloc[0]
    with Recording(source_path) as recording:
        all_trials = read_trials(recording, float(recording.info['origin_s']))
    history = same_choice_history(all_trials)
    prevalence = pd.read_csv(source / 'local_response_validation/family_decoding/trial_family_prevalence.csv')
    selected = pd.read_csv(source / 'recordings/2024-12-10/trials.csv')
    fields = ['stored_trial_index', 'rewarded', 'animal_response', 'bout_duration_s',
              'goCue_start_time', 'reward_probabilityL', 'reward_probabilityR']
    frame = prevalence.merge(history, on='stored_trial_index', validate='one_to_one').merge(
        selected[fields], on='stored_trial_index', validate='one_to_one')
    if len(frame) != len(selected):
        raise ValueError('Missing behavioral history for selected neural trials.')
    np.testing.assert_array_equal(frame.reward, frame.rewarded)
    np.testing.assert_array_equal(frame.right, frame.animal_response)
    frame['recording_minute'] = frame.onset_s / 60
    frame['reaction_time'] = frame.onset_s - frame.goCue_start_time
    frame['chosen_probability'] = np.where(frame.right == 1, frame.reward_probabilityR, frame.reward_probabilityL)
    summaries, effects = analyze(frame, cfg)
    frame.to_csv(output / 'trial_history.csv', index=False)
    summaries.to_csv(output / 'history_group_means.csv', index=False)
    effects.to_csv(output / 'history_effects.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    with plt.rc_context({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False}):
        plot(cfg, output, summaries, effects)
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>R6 omission history</title>
<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 24px}img{width:100%}p{line-height:1.6}td,th{padding:6px;border:1px solid #ddd}table{border-collapse:collapse}</style>
<h1>R6 recruitment following same-choice omissions</h1>
<p>Primary hypothesis: on a rewarded trial, the fraction of neurons assigned to R6 is higher after at least two consecutive omissions for that choice than after zero or one. Left and right histories are tracked independently; opposite-side trials and no-choice trials do not reset a side’s history. Counts are recorded before incorporating the current trial’s outcome. The complete behavioral trial table supplies history, including trials omitted from neural response analysis. Before the first observed reward on a side, the streak is left-censored; those current observations are excluded from comparisons. Unknown outcomes or automatic-water trials censor history until the next valid reward.</p>
<p>R6 prevalence is neuron membership, not firing-rate amplitude. The first three contrasts are unadjusted differences among rewarded trials. Context-adjusted linear models include a multiple-omission indicator, choice, categorical chosen-side reward probability, and a cubic spline in recording time (4 knots). The second adjustment adds a cubic spline in bout duration (3 knots) and response latency. Duration may itself be part of the response to reward; the two adjustments are therefore shown separately. Models estimate a common history effect across sides; raw side-specific results are also shown.</p>
<p>Intervals use 2,000 resamples of 20 consecutive original task-trial blocks. Blocks are resampled with replacement; histories are computed once from the real trial sequence, and regressions are refit with block multiplicities. This accounts approximately for local dependence but is an observational, single-session analysis with fixed learned family labels, not a causal test or a test of the uniqueness of six biological classes.</p>
<img src="r6_same_choice_omission_history.png" alt="R6 prevalence by omission history">
<h2>History-group means (fractions of neurons)</h2>''' + summaries.to_html(index=False, float_format=lambda x:f'{x:.4f}')
    + '<h2>Differences (fractions of neurons)</h2>' + effects.to_html(index=False, float_format=lambda x:f'{x:.4f}')
    + '<p><a href="trial_history.csv">Trial-level histories and prevalence</a> · <a href="history_effects.csv">Contrasts and intervals</a></p>')
    print(f'Behavioral trials: {len(all_trials)}; neural trials: {len(frame)}; known prior streak: {frame.prior_same_choice_omissions.notna().sum()}', flush=True)
    print(summaries.to_string(index=False), flush=True)
    print(effects.to_string(index=False), flush=True)
    print(f'Completed: {output}', flush=True)
