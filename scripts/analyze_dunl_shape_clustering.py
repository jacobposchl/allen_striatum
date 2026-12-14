"""Compare response-shape Ward cuts, trial-block generalization, and Leiden groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from src.data.io import resolve
from src.experiments.responses.dunl_shape_clustering import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dunl_shape_clustering.yaml')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    sys.path.insert(0, str(resolve(cfg.dependencies)))
    with threadpool_limits(limits=4):
        run(cfg)
