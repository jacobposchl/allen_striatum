"""Measure held-out peak-timing variance captured by increasing PCA dimensions."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.peak_timing_dimension_curve import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/peak_timing_dimension_curve.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
