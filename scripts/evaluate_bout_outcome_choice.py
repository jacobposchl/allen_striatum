"""Separate saved outcome-decoder performance by left and right choice."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.bout_outcome_choice import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_outcome_transfer.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
