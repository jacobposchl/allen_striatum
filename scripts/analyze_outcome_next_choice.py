"""Test outcome-dependent associations between neural groups and next choice."""
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']: os.environ[key]='4'

if __name__=='__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.outcome_next_choice import run
    run(OmegaConf.load('src/configs/outcome_next_choice.yaml'))
