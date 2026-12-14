"""Forecast response-pause onset from earlier neural shape, with leakage-safe validation."""
import hashlib
import importlib.metadata
import pickle
from pathlib import Path
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.shape_nonresponse_data import prepare_recording
from src.experiments.responses.shape_nonresponse_models import evaluate


def run(cfg, animal=None, audit_only=False):
    require_compute()
    distribution = importlib.metadata.distribution('aind-dynamic-foraging-models')
    if cfg.toolkit_commit not in (distribution.read_text('direct_url.json') or ''):
        raise ValueError('Use the pinned official-toolkit environment')
    filters = load_unit_filters()
    if OmegaConf.load(resolve(cfg.cohort_config)).unit_filters != filters:
        raise ValueError('Historical shape cohort uses different unit eligibility')
    cohort = pd.read_csv(resolve(cfg.cohort))
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(OmegaConf.to_yaml(cfg).encode())
    digest.update(OmegaConf.to_yaml(filters).encode())
    digest.update(resolve(cfg.cohort).read_bytes())
    for name in ['shape_nonresponse.py', 'shape_nonresponse_data.py', 'shape_nonresponse_models.py',
                 'shape_next_choice.py', 'shape_next_choice_data.py']:
        digest.update(Path(__file__).with_name(name).read_bytes())
    for recording in sorted(cohort.recording_file.unique()):
        source = resolve(cfg.recording_root) / (recording + '.h5')
        digest.update(f'{source}:{source.stat().st_size}:{source.stat().st_mtime_ns}'.encode())
    cache = resolve(cfg.cache) / digest.hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    resolved = OmegaConf.merge(cfg, dict(unit_filters=OmegaConf.to_container(filters),
        toolkit_version=distribution.version, cache_key=cache.name,
        target='Immediate next original trial is no response, conditional on a current response',
        observation='All neural/lick observations end at cue+5 s and at least 0.1 s before the next cue',
        shape='20 nonconstant DCT coefficients per neuron, normalized per trial; training-only population PCA',
        controls='Current/past choices, rewards, nonresponses, task probabilities, RT, outcome latency, trial progress, past cue gap, programmed bait availability, current licking; per-unit mean rate and modulation amplitude',
        validation='Nested rotating 25-trial blocks within each recording; six-source-row purge at both CV levels; three repeats',
        selection='Inner heldout log loss; neural models may fall back to simpler behavior/rate models',
        inference='Equal recordings within animals; equal animals; exact four-animal empirical bootstrap and sign flips; conditional block bootstrap within recordings',
        score='Mean heldout loss across repeats; no probability averaging for the primary score; ensemble averages only for plots'))
    OmegaConf.save(resolved, output / 'config.yaml')
    for index, (recording, units) in enumerate(cohort.groupby('recording_file', sort=True)):
        animal_id = int(units.animal.iloc[0])
        if animal is not None and animal_id != animal:
            continue
        identity = dict(recording_file=recording, animal=animal_id)
        data_path = cache / f'{recording}_data.pkl'
        if data_path.exists():
            with data_path.open('rb') as stream:
                data = pickle.load(stream)
        else:
            with Recording(resolve(cfg.recording_root) / (recording + '.h5')) as rec:
                data = prepare_recording(rec, units, cfg)
            with data_path.open('wb') as stream:
                pickle.dump(data, stream)
        audit = dict(**identity, **data['audit'])
        pd.DataFrame([audit]).to_csv(output / f'{recording}_audit.csv', index=False)
        print(f'{recording}: {audit["eligible_transitions"]} eligible transitions; '
              f'{audit["eligible_pause_onsets"]}/{audit["candidate_pause_onsets"]} pause onsets retained; '
              f'{audit["eligible_units"]} units.', flush=True)
        if audit_only:
            continue
        fit_path = cache / f'{recording}_evaluation.pkl'
        if fit_path.exists():
            with fit_path.open('rb') as stream:
                predictions, tuning = pickle.load(stream)
        else:
            predictions, tuning = evaluate(data, cfg, cfg.seed + index)
            with fit_path.open('wb') as stream:
                pickle.dump((predictions, tuning), stream)
        predictions.assign(**identity).to_csv(output / f'{recording}_predictions.csv', index=False)
        tuning.assign(**identity).to_csv(output / f'{recording}_tuning.csv', index=False)
        from src.experiments.responses.shape_next_choice import loss
        y = predictions.target_nonresponse.to_numpy()
        gain = (loss(y, predictions.rate.to_numpy()) - loss(y, predictions['shape'].to_numpy())).mean()
        print(f'  Shape increment over behavior/rate: {gain:+.5f} nats/trial.', flush=True)

