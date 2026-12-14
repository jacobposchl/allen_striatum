"""Inspect cell-type, identity, anatomy and rate composition of saved Ward groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('psth_folder', type=Path)
    args = parser.parse_args()
    from src.embeddings.cluster_composition import run
    run(args.psth_folder)
