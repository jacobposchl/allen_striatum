"""Plot tagged CP/ACB cell types in the selected DUNL behavioral groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.responses.dunl_behavior_cell_types import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/dunl_selected8/behavior_profiles')
    args = parser.parse_args()
    run(args.source)
