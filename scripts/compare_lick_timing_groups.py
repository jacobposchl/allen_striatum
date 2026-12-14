"""Compare saved neuronal timing groups across choice and outcome."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/lick_timing_clusters.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.tuning.lick_timing_group_comparison import run
    run(OmegaConf.load(args.config))


if __name__ == '__main__':
    main()
