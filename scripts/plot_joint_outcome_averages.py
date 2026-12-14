"""Average joint decoder latents by reward/omission for each neuron and plot UMAP."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:
        os.environ[name] = '4'
    from src.experiments.reconstruction.joint_outcome_averages import run
    run(args.source, device=args.device, seed=args.seed)
