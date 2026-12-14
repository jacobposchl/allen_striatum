"""Cut the response hierarchy and plot mean shapes and trial-category counts."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import resolve
from src.experiments.tuning.bout_response_clusters import run, plot_cluster_grid

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_response_maps.yaml')
    parser.add_argument('--grid', action='store_true', help='Compare mean curves for all configured K values.')
    args = parser.parse_args()
    (plot_cluster_grid if args.grid else run)(OmegaConf.load(resolve(args.config)))
