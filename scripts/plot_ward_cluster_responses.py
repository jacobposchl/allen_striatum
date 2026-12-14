"""Overlay reward and omission means for the six saved Ward groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('psth_folder', type=Path)
    args = parser.parse_args()
    from src.embeddings.ward_outcome_psth import plot_cluster_responses
    plot_cluster_responses(args.psth_folder)
