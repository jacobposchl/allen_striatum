"""Plot rolling response differences from the first twenty same-condition trials."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.condition_bout_response_change import run, plot_finite_drift

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/condition_bout_response_change.yaml')
    parser.add_argument('--finite-drift', action='store_true',
                        help='Filter the saved figure to neurons with finite drift_ptp.')
    args = parser.parse_args()
    require_compute()
    (plot_finite_drift if args.finite_drift else run)(OmegaConf.load(resolve(args.config)))
