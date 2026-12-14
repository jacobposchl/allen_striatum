"""Relate existing December 10 latent geometry to aligned running speed."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/cue_running_geometry.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.forecasting.cue_running_geometry import run
    run(OmegaConf.load(args.config))


if __name__ == '__main__':
    main()
