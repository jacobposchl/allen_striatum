"""Inspect same/different-neuron neighborhoods across firing-rate ranges."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/joint_neighbor_response_examples.yaml')
    args=parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.joint_neighbor_response_examples import run
    run(OmegaConf.load(args.config))
