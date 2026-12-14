"""Test recurrence of joint representations across distant reward-probability blocks."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/probability_recurrence.yaml')
    args=parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.probability_recurrence import run
    run(OmegaConf.load(args.config))
