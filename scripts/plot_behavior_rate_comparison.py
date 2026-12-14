"""Plot a smoothed rate heatmap and regional early/late behavior-rate scatters."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import resolve
from src.experiments.tuning.behavior_rate_comparison import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Completed trial_event_glm output')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = resolve(args.source)
    run(source, resolve(args.output) if args.output else source / 'behavior_rate_comparison')


if __name__ == '__main__':
    main()
