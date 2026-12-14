"""Compare full firing responses in duration-matched rewarded and omission bouts."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.duration_matched_bout_responses import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/duration_matched_bout_responses.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
