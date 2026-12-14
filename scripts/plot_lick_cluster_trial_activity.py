"""Plot choice-aligned cluster activity by recorded cell label."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/lick_cluster_trial_activity.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.tuning.lick_cluster_trial_activity import run
    run(OmegaConf.load(args.config))


if __name__ == '__main__':
    main()
