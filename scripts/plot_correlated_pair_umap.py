"""Highlight significant timing pairs and onset/offset bands on saved NuCLR UMAPs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.correlated_pair_umap import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/correlated_pair_umap.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
