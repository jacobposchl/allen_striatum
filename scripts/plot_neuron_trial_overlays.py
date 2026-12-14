"""Recolor a saved neuron trial UMAP with activity and behavioral histories."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/neuron_trial_projections_qc_unit132.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.reconstruction.neuron_trial_overlays import run
    run(cfg)
