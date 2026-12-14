"""Exploratory neuron readout contributions and held-out temporal discrimination."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score

from .bout_outcome_transfer import load_cache
from .bout_embedding_decoding import cross_validate
from .bout_decoding_metrics import TrialMetric


def blocked_auc(target, scores, folds, minimum=1):
    values, weights = [], []
    for fold in np.unique(folds):
        take = (folds == fold) & np.isfinite(scores)
        if min(np.sum(target[take] == 0), np.sum(target[take] == 1)) >= minimum:
            values.append(roc_auc_score(target[take], scores[take]))
            weights.append(take.sum())
    return np.average(values, weights=weights) if values else np.nan


def run(cfg):
    source, transfer = Path(cfg.source), Path(cfg.output)
    output = transfer/'neuron_contributions'
    output.mkdir(exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    protocol = OmegaConf.load(source/'task_decoding/config.yaml')
    sessions = [('dec10', 'December 10', source)] + [(s.name, s.label, Path(cfg.embedding_root)/s.name) for s in cfg.sessions]
    signature = OmegaConf.load(source/'config.yaml').encoder_signature
    all_rankings, all_temporal, summaries = [], [], []
    for name, label, path in sessions:
        if OmegaConf.load(path/'config.yaml').encoder_signature != signature:
            raise ValueError('Encoder mismatch')
        trials, units, rows, unit_rows, vectors = load_cache(path)
        n = len(trials)
        target = trials.rewarded.to_numpy(float)
        choice = trials.animal_response.to_numpy(int)
        prediction_cache = output/'cache'/f'{name}_held_out.npz'
        if name == 'dec10':
            with np.load(source/'task_decoding/cache/held_out_predictions.npz') as saved:
                np.testing.assert_array_equal(saved['trial_ids'], trials.stored_trial_index)
                np.testing.assert_array_equal(saved['point_trial_rows'], rows)
                np.testing.assert_array_equal(saved['point_unit_ids'], units.id.to_numpy()[unit_rows])
                ti = list(saved['target_names']).index('current_outcome')
                mi = list(saved['models']).index('embedding')
                prediction, folds = saved['prediction'][ti, mi].astype(float), saved['outer_fold']
            reference = pd.read_csv(source/'task_decoding/trial_predictions.csv')
            reference = reference.loc[reference.target.eq('current_outcome') & reference.model.eq('embedding')]
            expected = reference.set_index('trial_index').loc[trials.stored_trial_index, 'prediction'].to_numpy()
        else:
            reference = pd.read_csv(transfer/'within_session'/f'{name}_trial_predictions.csv')
            np.testing.assert_array_equal(reference.stored_trial_index, trials.stored_trial_index)
            folds = reference.fold.to_numpy()-1
            expected = reference.within_session_score.to_numpy()
            if prediction_cache.exists():
                with np.load(prediction_cache) as saved:
                    np.testing.assert_array_equal(saved['trial_ids'], trials.stored_trial_index)
                    np.testing.assert_array_equal(saved['rows'], rows)
                    np.testing.assert_array_equal(saved['unit_rows'], unit_rows)
                    prediction = saved['prediction']
            else:
                prediction, _ = cross_validate(vectors, rows, target, np.arange(n), folds, protocol)
                np.savez_compressed(prediction_cache, prediction=prediction, rows=rows, unit_rows=unit_rows,
                                    trial_ids=trials.stored_trial_index.to_numpy())
        counts = np.bincount(rows, minlength=n)
        sums = np.bincount(rows, weights=prediction, minlength=n)
        population = sums/counts
        np.testing.assert_allclose(population, expected, atol=1e-6)
        if (counts < 2).any():
            raise ValueError('Leave-one-out population needs at least two active neurons per trial')
        population_auc = blocked_auc(target, population, folds)
        score_matrix = np.full((n, len(units)), np.nan)
        score_matrix[rows, unit_rows] = prediction
        rankings, temporal = [], []
        for j, unit in units.iterrows():
            scores = score_matrix[:, j]
            active = np.isfinite(scores)
            reward_n, omission_n = int(target[active].sum()), int((target[active] == 0).sum())
            omitted = population.copy()
            omitted[active] = (sums[active]-scores[active])/(counts[active]-1)
            eligible = active.mean() >= .5 and min(reward_n, omission_n) >= 10
            row = dict(session=name, unit_id=int(unit.id), region=unit.brain_region, cell_label=unit.label,
                quality=unit.decoder_label, active_trials=int(active.sum()), coverage=active.mean(),
                reward_trials=reward_n, omission_trials=omission_n, eligible=eligible,
                population_auc=population_auc, delta_auc=population_auc-blocked_auc(target, omitted, folds),
                delta_mse=np.mean((omitted-target)**2-(population-target)**2),
                individual_auc=blocked_auc(target, scores, folds, minimum=5))
            for value, side in [(0, 'left'), (1, 'right')]:
                take = choice == value
                row[f'{side}_individual_auc'] = blocked_auc(target[take], scores[take], folds[take], minimum=5)
                row[f'{side}_delta_auc'] = blocked_auc(target[take], population[take], folds[take])-blocked_auc(target[take], omitted[take], folds[take])
            rankings.append(row)
            for value, side in [(None, 'All'), (0, 'Left'), (1, 'Right')]:
                for fold in np.unique(folds):
                    take = active & (folds == fold)
                    if value is not None:
                        take &= choice == value
                    rewards, omissions = int(target[take].sum()), int((target[take] == 0).sum())
                    valid = min(rewards, omissions) >= 5
                    auc = roc_auc_score(target[take], scores[take]) if valid else np.nan
                    matched = roc_auc_score(target[take], population[take]) if valid else np.nan
                    temporal.append(dict(session=name, unit_id=int(unit.id), choice=side, fold=int(fold+1),
                        center_minute=float(trials.goCue_start_time[folds == fold].mean()/60),
                        trials=int(take.sum()), reward_trials=rewards, omission_trials=omissions,
                        individual_auc=auc, matched_population_auc=matched, relative_auc=auc-matched))
        ranking = pd.DataFrame(rankings).sort_values(['eligible', 'delta_auc', 'delta_mse', 'unit_id'], ascending=[False, False, False, True])
        ranking['auc_rank_with_ties'] = np.nan
        ranking.loc[ranking.eligible, 'auc_rank_with_ties'] = ranking.loc[ranking.eligible, 'delta_auc'].rank(method='min', ascending=False)
        ranking['rank'] = np.nan
        ranking.loc[ranking.eligible, 'rank'] = np.arange(1, ranking.eligible.sum()+1)
        temporal = pd.DataFrame(temporal)
        top_ids = ranking.loc[ranking.eligible, 'unit_id'].head(12).to_numpy()
        # Conditional uncertainty for displayed contributions; ranking itself uses the same held-out data.
        rng = np.random.default_rng(int(cfg.seed))
        bootstrap = []
        for _ in range(int(protocol.bootstrap_repeats)):
            block = int(protocol.bootstrap_block_trials)
            starts = rng.integers(n, size=int(np.ceil(n/block)))
            ids = ((starts[:, None]+np.arange(block)) % n).ravel()[:n]
            bootstrap.append(np.bincount(ids, minlength=n))
        population_metric = TrialMetric(target, population, np.arange(n), True, n, folds)
        population_boot = np.array([population_metric(b) for b in bootstrap])
        for unit_id in top_ids:
            j = int(np.flatnonzero(units.id.to_numpy() == unit_id)[0])
            scores = score_matrix[:, j]
            active = np.isfinite(scores)
            omitted = population.copy()
            omitted[active] = (sums[active]-scores[active])/(counts[active]-1)
            metric = TrialMetric(target, omitted, np.arange(n), True, n, folds)
            delta_boot = population_boot-np.array([metric(b) for b in bootstrap])
            lo, hi = np.nanquantile(delta_boot, [.025,.975])
            ranking.loc[ranking.unit_id.eq(unit_id), ['delta_ci_low','delta_ci_high']] = [lo,hi]
            error_delta = (omitted-target)**2-(population-target)**2
            error_boot = np.array([np.dot(b,error_delta)/b.sum() for b in bootstrap])
            lo, hi = np.nanquantile(error_boot, [.025,.975])
            ranking.loc[ranking.unit_id.eq(unit_id), ['mse_ci_low','mse_ci_high']] = [lo,hi]
        for side in ['All','Left','Right']:
            part = temporal.loc[temporal.choice.eq(side)].groupby('unit_id')
            for field in ['individual_auc', 'relative_auc']:
                spread = part[field].agg(lambda s: s.max()-s.min() if s.notna().sum() >= 3 else np.nan)
                ranking[f'{side.lower()}_{field}_range'] = ranking.unit_id.map(spread)
        ranking.to_csv(output/f'{name}_neuron_ranking.csv', index=False)
        temporal.to_csv(output/f'{name}_temporal_decoding.csv', index=False)
        plot(ranking, temporal, top_ids, label, output/f'{name}_top_neurons.png')
        plot_population(ranking, temporal, label, output/f'{name}_population_temporal.png')
        all_rankings.append(ranking)
        all_temporal.append(temporal)
        top = ranking.loc[ranking.unit_id.isin(top_ids)]
        summaries.append(dict(session=name, eligible_units=int(ranking.eligible.sum()), population_auc=population_auc,
            median_top_auc=float(top.individual_auc.median()), median_top_temporal_auc_range=float(top.all_individual_auc_range.median()),
            median_top_relative_auc_range=float(top.all_relative_auc_range.median())))
        print(f'\n{label}: {ranking.eligible.sum()} eligible neurons; population AUC {population_auc:.3f}', flush=True)
        print(ranking[['unit_id','region','cell_label','delta_auc','individual_auc','left_individual_auc','right_individual_auc','all_individual_auc_range','all_relative_auc_range']].head(5).round(4).to_string(index=False), flush=True)
    pd.concat(all_rankings).to_csv(output/'all_neuron_rankings.csv', index=False)
    pd.DataFrame(summaries).to_csv(output/'session_summary.csv', index=False)
    plot_overview(all_rankings, all_temporal, sessions, output/'top_neurons_over_time.png')
    (output/'methods.txt').write_text(
        'Exploratory ranking of unit embeddings in shared within-session outcome decoders, using nested out-of-fold predictions.\n'
        'December 10 predictions reused; other sessions reproduce existing within-session predictions and verify trial averages.\n'
        'Contribution = within-block population AUC minus AUC after omitting that unit score from the per-trial average.\n'
        'Inactive units have no score to omit. Remaining scores reaveraged; decoder and encoder NOT refitted or ablated.\n'
        'Ranking eligibility: active on >=50% of eligible trials and >=10 reward and >=10 omission trials. All units retained in CSV.\n'
        'AUC ties broken by increase in held-out mean squared error after omission; tied AUC ranks also saved explicitly.\n'
        'Individual AUC uses the same population-trained shared decoder on one unit embedding; no separately trained unit classifier.\n'
        'Temporal AUC computed within the original five held-out blocks; minimum five reward and five omission trials per unit/choice/block.\n'
        'Relative AUC subtracts population AUC evaluated on exactly that unit active trials in the block.\n'
        'Ranges require >=3 valid blocks. Missing cells indicate insufficient active trials, not chance performance.\n'
        'Top-12 contribution intervals: 500 circular 20-trial block bootstrap samples, conditional on fitted decoders, unadjusted.\n'
        'Ranking and top-unit inspection use the same held-out evaluation data: exploratory selection, not independently validated neuron significance.\n'
        'Time variation includes fold-specific decoder changes, behavior and sampling changes; not a test of intrinsic biological drift.\n'
        'Encoder population attention makes each unit embedding population-contextual; omission is readout contribution, not isolated neuron or causal importance.\n')
    print(pd.DataFrame(summaries).round(4).to_string(index=False))


def plot(ranking, temporal, top_ids, label, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(18, 8), gridspec_kw={'width_ratios':[1.3,1,1,1]})
    top = ranking.set_index('unit_id').loc[top_ids]
    y = np.arange(len(top))
    tied = top.delta_auc.nunique() == 1
    values, low, high = (top.delta_mse, top.mse_ci_low, top.mse_ci_high) if tied else (top.delta_auc, top.delta_ci_low, top.delta_ci_high)
    axes[0].errorbar(values, y, xerr=np.maximum(0,np.vstack([values-low,high-values])),
                     fmt='o', color='#2568a5', capsize=2)
    axes[0].set_yticks(y, [f'{i} · {r.region} · {r.cell_label}' for i,r in top.iterrows()])
    axes[0].set_ylim(len(top)-.5,-.5)
    axes[0].axvline(0,color='gray',lw=1)
    axes[0].set(title='Readout contribution · AUC tied' if tied else 'Readout contribution',
                xlabel='MSE increase when score omitted' if tied else 'AUC drop when score omitted')
    axes[0].ticklabel_format(axis='x',style='sci',scilimits=(0,0))
    axes[0].spines[['top','right']].set_visible(False)
    for ax, side in zip(axes[1:],['All','Left','Right']):
        data=temporal.loc[temporal.choice.eq(side)]
        matrix=data.pivot(index='unit_id',columns='fold',values='individual_auc').reindex(top_ids)
        cmap=plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#cccccc')
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap=cmap,aspect='auto')
        times=data.groupby('fold').center_minute.first()
        ax.set_xticks(range(5),[f'{t:.0f}' for t in times])
        ax.set_yticks([])
        ax.set(title='Both choices' if side=='All' else f'{side} choice',xlabel='Block center (recording min)')
        for i in range(len(matrix)):
            for j in range(5):
                val=matrix.iloc[i,j]
                if np.isfinite(val):
                    ax.text(j,i,f'{val:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(val-.5)>.3 else 'black')
    fig.suptitle(f'{label} · Top 12 neuron embeddings by population readout contribution',fontsize=18)
    fig.subplots_adjust(left=.16,right=.89,bottom=.18,top=.88,wspace=.2)
    fig.colorbar(im,cax=fig.add_axes([.915,.25,.012,.55]),label='Individual embedding AUC (0.5 = chance)')
    fig.text(.04,.045,'Same neuron order throughout; AUC ties broken by prediction error. Gray: fewer than 5 active trials per outcome.\n'
             'Held-out shared-decoder scores; five chronological blocks. Ranking is exploratory; intervals are unadjusted.\n'
             'Omitting an embedding score does not remove that neuron from the encoder or establish causal importance.',fontsize=10)
    fig.savefig(destination,dpi=180)
    plt.close(fig)


def plot_population(ranking, temporal, label, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids=ranking.loc[ranking.eligible,'unit_id'].to_numpy()
    fig,axes=plt.subplots(1,3,figsize=(12,8),sharey=True)
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#cccccc')
    for ax,side in zip(axes,['All','Left','Right']):
        data=temporal.loc[temporal.choice.eq(side)]
        matrix=data.pivot(index='unit_id',columns='fold',values='relative_auc').reindex(ids)
        im=ax.imshow(matrix,aspect='auto',cmap=cmap,vmin=-.3,vmax=.3,interpolation='nearest')
        ax.set_xticks(range(5),[f'{x:.0f}' for x in data.groupby('fold').center_minute.first()])
        ax.set(title=side,xlabel='Block center (recording min)')
    axes[0].set_ylabel('Neuron rank by readout contribution (highest first)')
    fig.suptitle(f'{label} · Temporal decoding relative to population',fontsize=17)
    fig.subplots_adjust(left=.08,right=.86,bottom=.14,top=.9,wspace=.12)
    fig.colorbar(im,cax=fig.add_axes([.89,.22,.015,.6]),label='Unit AUC − population AUC on matched trials')
    fig.text(.04,.04,'Five held-out chronological blocks; at least 5 active trials per outcome per cell. Gray: insufficient data.\n'
             'Relative performance helps distinguish unit differences from changes shared by the population.',fontsize=10)
    fig.savefig(destination,dpi=180)
    plt.close(fig)


def plot_overview(rankings, temporals, sessions, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,10))
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#cccccc')
    for ax,ranking,temporal,(_,label,_) in zip(axes.ravel(),rankings,temporals,sessions):
        top=ranking.loc[ranking.eligible].head(8).set_index('unit_id')
        data=temporal.loc[temporal.choice.eq('All')]
        matrix=data.pivot(index='unit_id',columns='fold',values='individual_auc').reindex(top.index)
        im=ax.imshow(matrix,aspect='auto',cmap=cmap,vmin=0,vmax=1)
        ax.set_yticks(range(len(top)),[f'{i} · {r.region} · {r.cell_label}' for i,r in top.iterrows()],fontsize=9)
        ax.set_xticks(range(5),[f'{x:.0f}' for x in data.groupby('fold').center_minute.first()])
        ax.set(title=label,xlabel='Block center (recording min)')
        for i in range(len(top)):
            for j in range(5):
                v=matrix.iloc[i,j]
                if np.isfinite(v):
                    ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v-.5)>.3 else 'black',fontsize=10)
    fig.suptitle('Top neuron embeddings · Outcome decoding across the recording',fontsize=18)
    fig.subplots_adjust(left=.17,right=.88,top=.91,bottom=.13,hspace=.35,wspace=.65)
    fig.colorbar(im,cax=fig.add_axes([.91,.24,.015,.54]),label='Held-out individual embedding AUC (0.5 = chance)')
    fig.text(.04,.035,'Top 8 by population AUC contribution; ties broken by prediction error (March 31 AUC contributions are tied at zero).\n'
             'Both choices pooled. Five chronological held-out blocks; each block uses its own training-only decoder.\n'
             'Exploratory neuron ranking; embeddings contain population context.',fontsize=10)
    fig.savefig(destination,dpi=180)
    plt.close(fig)
