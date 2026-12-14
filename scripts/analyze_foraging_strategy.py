"""Compare strategies with the pinned Allen toolkit and within-recording held-out blocks."""
import argparse
import os
from pathlib import Path
import sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('OMP_NUM_THREADS', '2')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from src.experiments.responses.foraging_strategy import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/foraging_strategy.yaml')
    parser.add_argument('--animal', type=int)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(OmegaConf.load(args.config), animal=args.animal)

