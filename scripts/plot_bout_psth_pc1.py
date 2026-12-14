"""Reorder existing bout-onset PSTHs using the learned embeddings' PC1."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--component', type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load('src/configs/trial_embedding_clusters.yaml')
    for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.tuning.bout_psth_pc1 import run
    run(cfg,OmegaConf.load('src/configs/bout_onset_timing_clusters_5min.yaml'), component=args.component)
