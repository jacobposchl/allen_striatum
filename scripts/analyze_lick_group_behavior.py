"""Fit behavior and timing-group-augmented learning models."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[name]='4'

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.lick_group_behavior import run
    run(OmegaConf.load('src/configs/lick_group_behavior.yaml'))
