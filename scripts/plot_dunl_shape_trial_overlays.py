"""Color frozen response-shape UMAP dots by firing rate, time, outcome and history."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.responses.dunl_shape_trial_overlays import run

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/dunl_shape_trial_overlays.yaml')
    args=parser.parse_args()
    run(OmegaConf.load(args.config))
