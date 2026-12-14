"""Render the behavior GLM architecture for the presentation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/plots/glm_setup.png')
    args = parser.parse_args()
    from src.experiments.reconstruction.glm_setup_diagram import draw
    draw(args.output)
