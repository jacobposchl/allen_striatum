"""Compare response-axis angles with shuffled identities and inspect vertical examples."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from src.experiments.responses.dunl_vertical_directions import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dunl_shape_directions.yaml')
    parser.add_argument('--repeats', type=int, default=1000)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(OmegaConf.load(args.config), args.repeats)
