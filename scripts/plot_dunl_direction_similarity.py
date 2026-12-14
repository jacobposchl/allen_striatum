"""Plot neuron-by-neuron similarity of response-shape axes and their spread."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.responses.dunl_direction_similarity import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/dunl_shape_directions')
    parser.add_argument('--output', default='results/experiments/dunl_direction_similarity')
    args = parser.parse_args()
    run(args.source, args.output)
