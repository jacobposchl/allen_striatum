"""Recolor saved cue-trial UMAPs by reward history and programmed spout probabilities."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/cue_trial_latents.yaml',
                        help='Cue-trial configuration whose output contains the saved coordinates')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.forecasting.cue_reward_colors import run
    run(OmegaConf.load(args.config).output)


if __name__ == '__main__':
    main()
