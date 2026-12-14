"""Plot saved joint-space neighbors as temporally smoothed response heatmaps."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/joint_neighbor_response_examples.yaml')
    parser.add_argument('--smoothing-ms', type=float, default=100)
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.joint_neighbor_heatmaps import run
    run(OmegaConf.load(args.config), args.smoothing_ms)
