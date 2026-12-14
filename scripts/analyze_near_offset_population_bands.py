"""Quantify near-offset population peaks and check short-bout overlap."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.near_offset_population_bands import run
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/near_offset_population_bands.yaml')
    args=parser.parse_args();run(OmegaConf.load(args.config))
