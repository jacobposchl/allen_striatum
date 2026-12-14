"""Recompute saved-neighbor similarity over complete observed responses."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/joint_response_retrieval.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.response_retrieval import rescore_full_window
    rescore_full_window(OmegaConf.load(args.config))
