"""Compare response-template distortion and separation across hierarchy cuts."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import resolve
from src.experiments.tuning.bout_cluster_tradeoff import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_response_maps.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(resolve(args.config)))
