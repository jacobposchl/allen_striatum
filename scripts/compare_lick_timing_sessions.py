"""Compare local lick-relative lag distributions in two sessions."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', nargs=2, required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    from src.experiments.tuning.lick_timing_session_comparison import compare
    compare(args.sources, args.output)
