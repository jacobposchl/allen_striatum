"""Decode mean positive-minus-negative RPE firing responses on held-out groups."""
import argparse
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/nuclr_rpe_response_decoder.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.tuning.nuclr_rpe_response_decoder import run
    run(OmegaConf.load(args.config))
