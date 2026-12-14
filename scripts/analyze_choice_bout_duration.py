"""Measure choice-bout duration variance and within-neuron shape associations."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.choice_bout_duration import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/choice_bout_duration.yaml')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if not args.plot_only:
        require_compute()
    run(OmegaConf.load(resolve(args.config)), plot_only=args.plot_only)
