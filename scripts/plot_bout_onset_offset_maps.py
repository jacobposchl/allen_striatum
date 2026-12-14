"""Plot response similarity and UMAP using concatenated onset/offset responses."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import resolve
from src.experiments.tuning.bout_onset_offset_maps import run, plot_pooled_overview

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_onset_offset_maps.yaml')
    parser.add_argument('--pooled-overview', action='store_true',
                        help='Use cached vectors to plot pooled UMAPs and cumulative PCA variance.')
    args = parser.parse_args()
    cfg = OmegaConf.load(resolve(args.config))
    if args.pooled_overview:
        plot_pooled_overview(cfg)
    else:
        run(cfg)
