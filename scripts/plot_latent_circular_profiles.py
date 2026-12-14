"""Plot each session's latent activation distributions around a shared circle."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.forecasting.latent_circular_profiles import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/latent_circular_profiles.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
