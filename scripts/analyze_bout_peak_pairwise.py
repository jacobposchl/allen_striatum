"""Analyze correlated neuronal peak-timing changes around lick-bout onset/offset."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data.io import require_compute
from src.experiments.tuning.bout_peak_pairwise import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/bout_event_peak_timing_5trials.yaml')
    parser.add_argument('--minimum-coverage',type=float,default=.8)
    parser.add_argument('--minimum-count',type=int,default=40)
    parser.add_argument('--minimum-conditions',type=int,default=3)
    parser.add_argument('--null-grid-step',type=float,default=.001)
    args=parser.parse_args();require_compute()
    run(args.config,args.minimum_coverage,args.minimum_count,args.minimum_conditions,args.null_grid_step)
