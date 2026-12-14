"""Plot one neuron–trial latent average per neuron, or one per neuron and outcome."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/neuron_trial_averages.yaml')
    coloring = parser.add_mutually_exclusive_group()
    coloring.add_argument('--ccf-only', action='store_true', help='Color existing all-trial neuron averages by CCF position')
    coloring.add_argument('--probe-only', action='store_true', help='Color existing all-trial neuron averages by position along the probe')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.reconstruction.neuron_trial_averages import run, plot_average_position
    if not (args.ccf_only or args.probe_only):
        run(cfg)
    plot_average_position(cfg, probe=args.probe_only)


if __name__ == '__main__':
    main()
