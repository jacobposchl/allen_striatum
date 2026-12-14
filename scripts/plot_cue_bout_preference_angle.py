"""Plot continuous trial preference angles and actual response shapes along them."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.cue_bout_preference_angle import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/cue_bout_preference_angle.yaml')
    args = parser.parse_args()
    require_compute()
    run(OmegaConf.load(resolve(args.config)))
