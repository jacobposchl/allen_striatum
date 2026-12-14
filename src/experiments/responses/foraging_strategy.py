"""Within-recording, nested blocked evaluation of interpretable foraging strategies."""
import hashlib
import importlib.metadata
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.experiments.responses.foraging_strategy_data import load_trials, sequences
from src.experiments.responses.foraging_strategy_models import (
    fit_hmms, hmm_predict, fit_controls, fit_agents, losses,
)


def select_inner(table, train, cfg, seed):
    available = sorted(table.loc[train, 'fold'].unique())
    inner_predictions, diagnostics = [], []
    for index in range(cfg.inner_folds):
        heldout = available[index * len(available) // cfg.inner_folds]
        validation = train & table.fold.eq(heldout).to_numpy()
        inner_train = train & ~validation
        data, _ = sequences(table, inner_train)
        fitted, diagnostic = fit_hmms(data, cfg, seed + index * 19)
        predicted, _ = hmm_predict(fitted, table, cfg, evaluation_mask=train)
        probabilities = {f'hmm_{k}': p for k, p in predicted.items()}
        probabilities.update(fit_controls(table, inner_train, cfg, evaluation_mask=train))
        for name, p in probabilities.items():
            frame = table.loc[validation, ['recording_file', 'block']].copy()
            frame['model'] = name
            frame['loss'] = losses(p[validation], table.choice.to_numpy()[validation])[0]
            inner_predictions.append(frame)
        diagnostics.extend(dict(**row, stage=f'inner_{index}') for row in diagnostic)
    scores = pd.concat(inner_predictions, ignore_index=True)
    mean = scores.groupby('model').loss.mean()
    best_k = min(cfg.states, key=lambda k: mean[f'hmm_{k}'])
    block = scores.groupby(['recording_file', 'block', 'model']).loss.mean().unstack('model')
    selected = best_k
    # Prefer the simpler state count when its paired validation deficit is at
    # most one standard error across contiguous blocks. No outer outcomes used.
    for k in cfg.states:
        difference = block[f'hmm_{k}'] - block[f'hmm_{best_k}']
        if difference.mean() <= difference.std(ddof=1) / np.sqrt(len(difference)) + 1e-12:
            selected = k
            break
    baseline = mean[['persistence', 'session_glm', 'drift', 'hmm_1']].idxmin()
    return selected, baseline, mean.to_dict(), diagnostics


def evaluate_fold(table, fold, cfg, seed):
    test = table.fold.eq(fold).to_numpy()
    train = ~test
    selected, baseline, inner_scores, diagnostics = select_inner(table, train, cfg, seed)
    data, _ = sequences(table, train)
    fitted, diagnostic = fit_hmms(data, cfg, seed + 100)
    diagnostics.extend(dict(**row, stage='outer') for row in diagnostic)
    predicted, states = hmm_predict(fitted, table, cfg, posteriors=True)
    probabilities = {f'hmm_{k}': p for k, p in predicted.items()}
    probabilities.update(fit_controls(table, train, cfg))
    # Shared native one-state response model makes binary-agent comparisons
    # well-defined on all task trials, including no responses.
    agents, diagnostic = fit_agents(data, table, 1 - predicted[1][:, 2], cfg, seed + 200)
    probabilities.update(agents)
    diagnostics.extend(dict(**row, stage='outer') for row in diagnostic)
    probabilities['selected_hmm'] = predicted[selected]
    probabilities['selected_nonstate'] = probabilities[baseline]
    predictions = []
    for name, p in probabilities.items():
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-7)
        frame = table.loc[test, ['recording_file', 'animal', 'source_trial_row', 'block', 'choice', 'reward']].copy()
        frame['fold'], frame['model'] = fold, name
        frame[['p_left', 'p_right', 'p_no_response']] = p[test]
        frame['joint_loss'], frame['response_loss'], frame['side_loss'] = losses(p[test], frame.choice.to_numpy())
        frame['correct'] = p[test].argmax(axis=1) == frame.choice.to_numpy()
        predictions.append(frame)
    state_frame = table.loc[test, ['recording_file', 'animal', 'source_trial_row']].copy()
    state_frame['fold'], state_frame['selected_states'] = fold, selected
    for k, (before, after) in states.items():
        for state in range(k):
            state_frame[f'k{k}_before_{state}'] = before[test, state]
            state_frame[f'k{k}_filtered_{state}'] = after[test, state]
    selection = dict(fold=fold, selected_states=selected, selected_nonstate=baseline,
                     train_trials=int(train.sum()), test_trials=int(test.sum()), **inner_scores)
    return dict(predictions=pd.concat(predictions, ignore_index=True), states=state_frame,
                selection=selection, diagnostics=diagnostics, fitted=fitted)


def checkpoint_key(cfg, table):
    digest = hashlib.sha256(OmegaConf.to_yaml(cfg).encode())
    digest.update(pd.util.hash_pandas_object(table).to_numpy().tobytes())
    for name in ['foraging_strategy.py', 'foraging_strategy_data.py', 'foraging_strategy_models.py']:
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()[:16]


def run(cfg, animal=None):
    require_compute()
    version = importlib.metadata.version('aind-dynamic-foraging-models')
    distribution = importlib.metadata.distribution('aind-dynamic-foraging-models')
    direct = distribution.read_text('direct_url.json')
    if not direct or cfg.toolkit_commit not in direct:
        raise ValueError('Install the configured official toolkit commit before running')
    table, audit, filters = load_trials(cfg)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    resolved = OmegaConf.merge(cfg, dict(unit_filters=OmegaConf.to_container(filters), toolkit_version=version,
        validation='Rotating within-recording blocks; train history resets at every gap; causal test filtering',
        binary_agents='No-response trials pause learning; common native one-state response model',
        selected_states='Smallest within one paired block standard error of best inner validation score'))
    OmegaConf.save(resolved, output / 'config.yaml')
    audit.to_csv(output / 'cohort_audit.csv', index=False)
    table.to_csv(output / 'task_trials.csv', index=False)
    cache = resolve(cfg.cache) / checkpoint_key(cfg, table)
    cache.mkdir(parents=True, exist_ok=True)
    for animal_id, group in table.groupby('animal', sort=True):
        if animal is not None and animal_id != animal:
            continue
        group = group.reset_index(drop=True)
        predictions, selections, diagnostics, heldout_states = [], [], [], []
        for fold in range(cfg.outer_folds):
            path = cache / f'{animal_id}_fold{fold}.pkl'
            if path.exists():
                with path.open('rb') as stream:
                    result = pickle.load(stream)
            else:
                print(f'Animal {animal_id}, outer fold {fold + 1}/{cfg.outer_folds}: fitting.', flush=True)
                result = evaluate_fold(group, fold, cfg, cfg.seed + int(animal_id) + fold * 1000)
                with path.open('wb') as stream:
                    pickle.dump(result, stream)
            predictions.append(result['predictions'])
            selections.append(dict(animal=animal_id, **result['selection']))
            diagnostics.extend(dict(animal=animal_id, fold=fold, **row) for row in result['diagnostics'])
            heldout_states.append(result['states'])
            print(f'  Selected K={result["selection"]["selected_states"]}; '
                  f'nonstate={result["selection"]["selected_nonstate"]}', flush=True)
        for name, records in [('predictions', pd.concat(predictions)), ('selection', pd.DataFrame(selections)),
                               ('fits', pd.DataFrame(diagnostics)), ('heldout_states', pd.concat(heldout_states))]:
            records.to_csv(output / f'{animal_id}_{name}.csv', index=False)
        # Full-data fits are for descriptive profiles only. Forecasting scores
        # above always use outer-training parameters and causal filtering.
        full_path = cache / f'{animal_id}_full.pkl'
        if full_path.exists():
            with full_path.open('rb') as stream:
                fitted = pickle.load(stream)
        else:
            fitted, _ = fit_hmms(sequences(group)[0], cfg, cfg.seed + int(animal_id))
            with full_path.open('wb') as stream:
                pickle.dump(fitted, stream)
        _, states = hmm_predict(fitted, group, cfg, posteriors=True)
        full_states = group.copy()
        parameters = []
        for count, fit in fitted.items():
            for state in range(count):
                full_states[f'k{count}_before_{state}'] = states[count][0][:, state]
                full_states[f'k{count}_filtered_{state}'] = states[count][1][:, state]
                for family, values in fit.params.emissions._asdict().items():
                    for index, value in enumerate(np.asarray(values)[state]):
                        parameters.append(dict(animal=animal_id, states=count, state=state,
                                               family=family, index=index, value=value))
                for target, value in enumerate(np.asarray(fit.params.transitions.transition_matrix)[state]):
                    parameters.append(dict(animal=animal_id, states=count, state=state,
                                           family='transition', index=target, value=value))
        full_states.to_csv(output / f'{animal_id}_descriptive_states.csv', index=False)
        pd.DataFrame(parameters).to_csv(output / f'{animal_id}_parameters.csv', index=False)
    print(f'Finished requested animals. Outputs: {output}', flush=True)

