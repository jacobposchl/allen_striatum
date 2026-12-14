"""Fit shared DUNL kernels and evaluate held-out trial bins against existing baselines."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from src.experiments.responses.dunl_responses import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dunl_responses.yaml')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(OmegaConf.merge(OmegaConf.load('src/configs/dunl_responses.yaml'), OmegaConf.load(args.config)))
