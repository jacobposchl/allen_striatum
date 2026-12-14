"""Compare OLS coefficient time sensitivity with the recorded drift metric."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.choice_rate_validation import run_drift


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/choice_rate_drift.yaml')
    args = parser.parse_args()
    require_compute()
    run_drift(OmegaConf.load(resolve(args.config)))
