"""Compare learned neuron embedding distances with 3D CCF distances."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.tuning.embedding_anatomical_distance import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/embedding_anatomical_distance.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
