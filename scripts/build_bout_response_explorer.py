"""Build the offline clickable population response explorer."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import resolve
from src.experiments.tuning.bout_response_explorer import build

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/bout_response_explorer.yaml')
    args=parser.parse_args()
    build(OmegaConf.load(resolve(args.config)))
