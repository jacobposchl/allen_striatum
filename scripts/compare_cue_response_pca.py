"""Compare response magnitude scaling and temporal smoothing in cue-response PCA."""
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
    parser.add_argument('--config', default='src/configs/cue_response_pca_comparison.yaml')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--umap-first10', action='store_true', help='Plot 2D UMAP of the first ten ordinary PC scores')
    mode.add_argument('--umap-colorways', action='store_true', help='Recolor saved first-ten-PC UMAPs by cell type, CCF, and mean firing rate')
    mode.add_argument('--umap-fr-only', action='store_true', help='Update only the log firing-rate colorway')
    mode.add_argument('--umap-pc-scores', action='store_true', help='Plot ten panels colored by individual PC scores')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.tuning.cue_response_pca_comparison import run, plot_first_ten_pc_umaps, plot_first_ten_pc_colorways, plot_first_ten_pc_score_maps
    cfg = OmegaConf.load(args.config)
    if args.umap_pc_scores:
        plot_first_ten_pc_score_maps(cfg)
    elif args.umap_fr_only:
        plot_first_ten_pc_colorways(cfg, firing_rate_only=True)
    elif args.umap_colorways:
        plot_first_ten_pc_colorways(cfg)
    elif args.umap_first10:
        plot_first_ten_pc_umaps(cfg)
    else:
        run(cfg)
