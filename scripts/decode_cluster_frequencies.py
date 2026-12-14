"""Decode reward history and next choice using training-only cluster phase frequencies."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.cluster_frequency_decoding import run
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/cluster_frequency_decoding.yaml')
    run(parser.parse_args().config)
