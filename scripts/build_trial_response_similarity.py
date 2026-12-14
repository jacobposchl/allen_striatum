"""Build a searchable offline trial-similarity gallery."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.trial_response_similarity import build

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/trial_response_similarity.yaml')
    args=parser.parse_args()
    build(OmegaConf.load(args.config))
