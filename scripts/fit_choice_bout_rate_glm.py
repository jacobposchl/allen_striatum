"""Fit choice-window OLS, validate across time, and check time-trend sensitivity."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.choice_bout_rate_glm import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/choice_bout_rate_glm.yaml')
    args = parser.parse_args()
    require_compute()
    run(OmegaConf.load(resolve(args.config)))
