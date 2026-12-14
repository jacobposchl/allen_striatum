"""Plot observed firing rates across the consecutive blocks of a trial-event GLM."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.io import resolve
from src.experiments.tuning.trial_event_prediction import plot_block_rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', type=Path, help='Defaults to SOURCE/block_firing_rates')
    args = parser.parse_args()
    source = resolve(args.source)
    output = resolve(args.output) if args.output else source / 'block_firing_rates'
    plot_block_rates(source, output)


if __name__ == '__main__':
    main()
