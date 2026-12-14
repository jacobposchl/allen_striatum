"""Describe fixed contrastive groups using physiology and raw-spike task responses."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dunl_contrastive_group_profiles.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from threadpoolctl import threadpool_limits
    from src.experiments.responses.dunl_contrastive_group_profiles import run
    with threadpool_limits(limits=2):
        run(OmegaConf.load(args.config))
