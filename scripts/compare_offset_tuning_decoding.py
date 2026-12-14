"""Compare December 10 bout-offset tuning changes with held-out outcome decoding."""
import argparse
import os
import sys
from pathlib import Path

for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='4'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.offset_decoding_association import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/offset_decoding_association.yaml')
    args=parser.parse_args()
    run(OmegaConf.load(args.config))
