"""Compare saved epoch UMAPs colored by selected neuron count per recording."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--epochs', type=int, nargs='+', default=[10, 20, 30, 40, 50])
    args = parser.parse_args()
    from src.embeddings.epoch_umap import plot_recording_size
    plot_recording_size(args.run_dir, args.epochs)
