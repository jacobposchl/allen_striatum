"""Inspect December 10 raw lick sequences before revised offset analysis."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.offset_behavior_audit import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/continuous_offset_decoding.yaml')
    run(OmegaConf.load(parser.parse_args().config))
