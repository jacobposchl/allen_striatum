"""Plot hierarchically ordered similarity of normalized bout response curves."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import resolve
from src.experiments.tuning.bout_response_similarity import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_response_maps.yaml')
    parser.add_argument('--split-conditions', action='store_true',
                        help='Fit and plot one independent hierarchy per trial category.')
    args = parser.parse_args()
    cfg = OmegaConf.load(resolve(args.config))
    cfg.split_conditions = args.split_conditions
    run(cfg)
