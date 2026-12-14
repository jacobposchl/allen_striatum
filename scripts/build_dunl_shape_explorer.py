"""Create the hoverable response-shape map from the frozen eight-kernel fit."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.responses.dunl_shape_explorer import build


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/dunl_selected8')
    parser.add_argument('--reconstructions', default='results/cache/dunl_selected8/test_reconstructions.npz')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    build(args.source, args.reconstructions, args.output)
