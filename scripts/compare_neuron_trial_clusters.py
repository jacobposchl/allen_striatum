"""Compare existing neuron trial clusters with Ward hierarchical clustering."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/neuron_trial_projections_qc_unit132.yaml')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--composition-only', action='store_true', help='Plot choice/outcome composition from saved cluster assignments.')
    mode.add_argument('--summarize-ward-cut', type=int, help='Plot responses and trial composition for a saved Ward cut.')
    parser.add_argument('--cluster-counts', nargs='+', type=int, help='Also compare these Ward cuts on the saved UMAP.')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.reconstruction.neuron_cluster_comparison import run, plot_composition, summarize_ward_cut
    if args.summarize_ward_cut is not None:
        summarize_ward_cut(cfg, args.summarize_ward_cut)
    elif args.composition_only:
        plot_composition(cfg)
    else:
        run(cfg, cluster_counts=args.cluster_counts)
