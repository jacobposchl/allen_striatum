"""Train December 10 choice-specific outcome decoders and evaluate transfer."""
import argparse
import os
import sys
from pathlib import Path

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '4'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.bout_choice_decoders import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_outcome_transfer.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
