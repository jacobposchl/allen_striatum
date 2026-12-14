"""Plot December 10 cue-aligned trial licking heatmaps and mean lick PSTHs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.cue_lick_trials import run
    run(OmegaConf.load('src/configs/lick_cluster_embedding_umap.yaml'),
        OmegaConf.load('src/configs/bout_onset_timing_clusters_5min.yaml'))
