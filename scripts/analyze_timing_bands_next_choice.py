"""Test whether past/current population timing predicts the immediately next choice."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.timing_bands_next_choice import run
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/timing_bands_next_choice.yaml')
    args=parser.parse_args();run(OmegaConf.load(args.config))
