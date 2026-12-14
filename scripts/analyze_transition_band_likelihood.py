"""Estimate population band surprise given neuronal timing transitions and task context."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.transition_band_likelihood import run
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/transition_band_likelihood.yaml')
    run(parser.parse_args().config)
