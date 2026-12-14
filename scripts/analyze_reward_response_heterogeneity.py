"""Analyze all CP/ACB units using reward, RPE and ipsi/contra response features."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/reward_response_heterogeneity.yaml')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.tuning.reward_response_heterogeneity import run
    run(OmegaConf.load(args.config), args.summarize_only)
