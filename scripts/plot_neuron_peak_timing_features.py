"""Build per-neuron trial timing features and visualize PCA and UMAP."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.neuron_peak_timing_features import run, run_more_dimensions, recolor_more_dimensions

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/neuron_peak_timing_features.yaml')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--more-dimensions', action='store_true', help='Reuse saved features and PCA; fit a higher-dimensional UMAP.')
    mode.add_argument('--recolor-more-dimensions', action='store_true', help='Recolor saved higher-dimensional coordinates by metadata.')
    args = parser.parse_args()
    runner = recolor_more_dimensions if args.recolor_more_dimensions else run_more_dimensions if args.more_dimensions else run
    runner(OmegaConf.load(args.config))
