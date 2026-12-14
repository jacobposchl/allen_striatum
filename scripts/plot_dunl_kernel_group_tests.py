"""Plot matched anatomical, cell-type, and outcome comparisons for eight DUNL kernels."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import resolve
from src.experiments.responses.dunl_kernel_group_tests_plot import draw


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/dunl_selected8/group_tests')
    args = parser.parse_args()
    draw(resolve(args.source))
