"""Measure firing-rate association with mean population cosine distance."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--epoch', type=int, default=10)
    args = parser.parse_args()
    from src.embeddings.rate_distance_association import run
    run(args.run_dir, args.epoch)
