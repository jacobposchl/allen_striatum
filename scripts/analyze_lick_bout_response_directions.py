"""Fit shared embedding directions for sustained licking onset and offset."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.lick_bout_response_directions import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/lick_bout_response_directions.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
