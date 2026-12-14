"""Plot held-out Pearson r and R² for a saved trial-event GLM recording."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.io import resolve
from src.experiments.tuning.trial_event_prediction import plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='Completed trial_event_glm output directory')
    parser.add_argument('--output', type=Path, help='Defaults to SOURCE/prediction_quality')
    parser.add_argument('--view', choices=['population', 'all', 'unit'], default='population')
    parser.add_argument('--unit-id', type=int)
    args = parser.parse_args()
    if args.view == 'unit' and args.unit_id is None:
        parser.error('--view unit requires --unit-id')
    source = resolve(args.source)
    plot(source, resolve(args.output) if args.output else source / 'prediction_quality', args.view, args.unit_id)


if __name__ == '__main__':
    main()
