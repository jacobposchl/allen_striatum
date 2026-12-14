"""Compare D1 and D2 kernel usage separately within CP and ACB."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import resolve
from threadpoolctl import threadpool_limits
from src.experiments.responses.dunl_regional_cell_types import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/dunl_selected8/group_tests')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(resolve(args.source))
