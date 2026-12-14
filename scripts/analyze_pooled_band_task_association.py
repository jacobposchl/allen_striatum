"""Test pooled peak-timing bands against choice, outcome, and their interaction."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.pooled_band_task_association import run
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/pooled_band_task_association.yaml')
    args=parser.parse_args();run(OmegaConf.load(args.config))
