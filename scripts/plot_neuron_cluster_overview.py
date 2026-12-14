"""Combine a neuron's clustered UMAP, chronological similarity, and observed activity."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/neuron_trial_projections.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.neuron_cluster_overview import run
    run(OmegaConf.load(args.config))
