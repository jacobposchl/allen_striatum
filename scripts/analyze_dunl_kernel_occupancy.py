"""Measure held-out kernel usage by neuron and compare anatomical and cell-type groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from src.experiments.responses.dunl_kernel_occupancy import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dunl_kernel_occupancy.yaml')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(OmegaConf.load(args.config))
