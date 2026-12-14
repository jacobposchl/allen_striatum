"""Rank individual neurons by noise-adjusted DUNL shape variability and annotate trial types."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from src.experiments.responses.dunl_shape_flexibility import run

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/dunl_shape_flexibility.yaml')
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        run(OmegaConf.load(args.config))
