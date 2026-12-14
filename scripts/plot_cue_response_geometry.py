"""Plot PCA, UMAP, and explained variance of four cue-aligned response curves."""
import argparse
import os
from pathlib import Path
import sys

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/cue_response_geometry.yaml')
    parser.add_argument('--pc1-diagnostic', action='store_true', help='Inspect saved PC1 and firing rates without refitting')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.tuning.cue_response_geometry import run, plot_pc1_firing_rate_diagnostic
    cfg = OmegaConf.load(args.config)
    if args.pc1_diagnostic:
        plot_pc1_firing_rate_diagnostic(cfg.output)
    else:
        run(cfg)
