"""Plot D1 and D2 distributions of trial-averaged pre-cue firing rate."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.responses.pre_cue_rate_distributions import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/pre_cue_rate_distributions.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
