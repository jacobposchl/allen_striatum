"""Fit six-dimensional UMAP to saved cue responses and color by animal."""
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
    parser.add_argument('--source', type=Path, default=Path('results/cue_response_geometry_100ms'))
    parser.add_argument('--anatomy', action='store_true', help='Recolor saved coordinates by CCF DV, ML, and AP without refitting')
    args = parser.parse_args()
    from src.experiments.tuning.cue_response_geometry import six_dimensional_umap, plot_six_dimensional_anatomy
    if args.anatomy:
        plot_six_dimensional_anatomy(args.source)
    else:
        six_dimensional_umap(args.source)
