"""Compare session and annotated-trial firing rates for each labeled unit."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.cell_type_firing_distributions import run_session_trial_scatter


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/session_trial_firing_scatter.yaml')
    args = parser.parse_args()
    run_session_trial_scatter(OmegaConf.load(args.config))
