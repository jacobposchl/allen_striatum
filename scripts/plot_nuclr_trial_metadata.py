"""Color the fixed non-averaged NuCLR UMAP by activity, time, and anatomy."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/nuclr_trial_metadata.yaml')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.tuning.nuclr_cue_trial_umap import plot_trial_metadata

    plot_trial_metadata(cfg)
