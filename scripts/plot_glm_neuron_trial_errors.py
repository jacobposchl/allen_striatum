"""Compare frozen GLMs and reconstruction at neuron–trial resolution."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dec10_glm_reconstruction_benchmark.yaml')
    parser.add_argument('--minimum-spikes', type=int,
                        help='Plot the saved held-out behavior comparison with this minimum count.')
    parser.add_argument('--absolute-delta-fr', type=float,
                        help='Also require absolute raw-baseline rate change strictly above this Hz threshold.')
    parser.add_argument('--color-by-delta-fr', action='store_true',
                        help='Color saved comparison points by signed raw-baseline firing-rate change.')
    args = parser.parse_args()
    if args.absolute_delta_fr is not None and args.minimum_spikes is None:
        parser.error('--absolute-delta-fr requires --minimum-spikes')
    if args.color_by_delta_fr and args.minimum_spikes is None:
        parser.error('--color-by-delta-fr requires --minimum-spikes (use 0 for no spike filter)')
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.reconstruction.glm_neuron_trial_errors import run, plot_filtered
    if args.minimum_spikes is None:
        run(cfg)
    else:
        plot_filtered(cfg, args.minimum_spikes, args.absolute_delta_fr, args.color_by_delta_fr)
