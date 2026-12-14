"""Predict upcoming nonresponses using the isolated official-toolkit environment."""
import argparse
import os
from pathlib import Path
import sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('OMP_NUM_THREADS', '2')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from src.experiments.responses.shape_nonresponse import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/shape_nonresponse.yaml')
    parser.add_argument('--animal', type=int)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(OmegaConf.load(args.config), args.animal, args.audit_only)

