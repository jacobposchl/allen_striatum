"""Compare reward and omission responses of D1, D2 and untagged units in a Ward group."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('psth_folder', type=Path)
    parser.add_argument('--group', type=int, default=2)
    args = parser.parse_args()
    from src.embeddings.ward_outcome_psth import plot_cluster_cell_types
    plot_cluster_cell_types(args.psth_folder, args.group)
