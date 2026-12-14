"""Annotate every HDF5 unit with behavior QC and plot changes in unit eligibility."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.behavior_quality_recovery import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/behavior_quality_recovery.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
