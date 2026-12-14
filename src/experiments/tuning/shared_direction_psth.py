"""Project each PSTH neuron's contributing trial embeddings onto the pooled axis."""
from pathlib import Path
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.tuning.trial_embedding_clusters import load_embeddings
from src.experiments.tuning.bout_psth_reference import run as plot_reference


def run(cfg):
    embedding_cfg=OmegaConf.load(cfg.embedding_config)
    source=Path(embedding_cfg.source)
    output=Path(cfg.correlations).parent
    pairs=pd.read_csv(output/'psth_selected_unit_bouts.csv')
    frame=pairs[['condition','unit_id','trial_index']].drop_duplicates().rename(columns={'trial_index':'stored_trial_index'})
    trials=pd.read_csv(source/'trials.csv');units=pd.read_csv(source/'units.csv')
    ti=pd.Series(np.arange(len(trials)),index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    ui=pd.Series(np.arange(len(units)),index=units.id).loc[frame.unit_id].to_numpy()
    frame['cue_time_s']=trials.goCue_start_time.to_numpy()[ti]
    with np.load(source/'cache/behavior_controls.npz') as cache:
        frame['cue_window_spike_count']=cache['rates'][ti,:,ui].sum(1)
    frame=frame[frame.cue_window_spike_count.gt(0)].reset_index(drop=True)
    vectors,_,_=load_embeddings(source,frame)
    with np.load(Path(cfg.output)/'pooled/cache/shared_direction.npz') as cache:
        coef=cache['coefficient'];intercept=float(cache['intercept'])
    assert coef.shape==(128,) and np.isfinite(coef).all()
    frame['embedding_score']=vectors.astype(float)@coef+intercept
    scores=frame.groupby(['condition','unit_id'],as_index=False).agg(embedding_score=('embedding_score','mean'),embedding_trials=('embedding_score','size'))
    support=pd.read_csv(output/'psth_unit_support.csv')
    check=support.merge(scores,on=['condition','unit_id'],how='left',validate='one_to_one')
    assert check.embedding_score.notna().all()
    psth_cfg=OmegaConf.load('src/configs/bout_onset_timing_clusters_5min.yaml')
    psth_cfg.output=str(output)
    plot_reference(psth_cfg,embedding_order=scores)
    print(f'Projected all {len(scores)} neuron–condition rows onto the same saved direction; original PSTH values retained.')
