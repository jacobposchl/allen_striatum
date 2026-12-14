"""Export the population t-statistic and magnitude/reliability slide figures."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.choice_rate_plots import run_summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/choice_rate_summary.yaml')
    args = parser.parse_args()
    require_compute()
    run_summary(OmegaConf.load(resolve(args.config)))
