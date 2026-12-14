"""Compare neuron response curves at matched mean firing rates."""
import argparse
import os
from pathlib import Path
import sys

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/rate_matched_response_profiles.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.tuning.rate_matched_response_profiles import run
    run(OmegaConf.load(args.config))
